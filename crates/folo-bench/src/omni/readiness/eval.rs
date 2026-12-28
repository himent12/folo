//! Deterministic 8-capability Real-World Readiness evaluation engine ([`evaluate_omni_readiness`]).
//!
//! Zero `libm`, zero file IO, bit-identical deterministic metrics and 128-bit FNV-1a fingerprints across
//! OS, build profiles, and rayon thread counts (wall-clock `detect_ms` is explicitly excluded from the
//! fingerprint).

use std::sync::OnceLock;

use folo_api::{CapabilityScore, OMNI_READINESS_ENGINE_VERSION, OmniRealWorldScorecard, ReadinessGrade};
use folo_data::Image;
use folo_data::world::{DoneFlag, env_entity_classes};
use folo_vision::Evaluator;
use rayon::prelude::*;

use super::tracker::DetectorKalmanTrackerEntry;
use super::{OmniReadinessConfig, Result};
use crate::omni::entries::frame_boxes_to_truths;
use crate::omni::eval::{
    add_scored_frame, env_err, eval_map50, passive_context, sanitize_detections, score_static_frames,
    validate_latency,
};
use crate::omni::{OmniBenchError, OmniEntry, StatelessOracleVisionEntry};
use crate::pixels::pow;
use crate::world::eval::{EpisodeSpec, GroundTruthEpisode, Targets, env_domain_tag};
use crate::world::report::{Digest128, clean_f64, digest_write, mean_f64};

const LIGHTING_VARIANTS: usize = 3;
const OCCLUSION_PRE_VISIBLE: usize = 2;

struct LightingSummary {
    clean_map50: f64,
    clean_gt: usize,
    stream_clean_map50: f64,
    shifted_map50: f64,
    shifted_gt: usize,
    retention: f64,
}

struct OcclusionSummary {
    per_gap: Vec<(u32, f64)>,
    entry_mean: f64,
    tracker_mean: f64,
    stateless_mean: f64,
    vs_tracker_delta: f64,
    total_gt: usize,
}

struct PassiveSummary {
    obs_map50: f64,
    obs_gt: usize,
    forecast_map50: f64,
    forecast_gt: usize,
    combined_map50: f64,
}

type ResolutionScalingRow = ([u32; 2], f64, f64);

struct SceneCutSummary {
    donor_clean_map50: f64,
    post_cut_map50: f64,
    drop_map50: f64,
    total_gt: usize,
}

/// Precomputed zero-`libm` RGB LUTs for the 3 deterministic lighting & palette shift variants:
/// - `0`: warm tint + contrast boost (`gamma = 0.90`)
/// - `1`: cool tint + gamma lift (`gamma = 1.20`)
/// - `2`: dim dusk palette shift (`gamma = 1.15`)
fn lighting_luts() -> &'static [[[u8; 256]; 3]; LIGHTING_VARIANTS] {
    static LUTS: OnceLock<[[[u8; 256]; 3]; LIGHTING_VARIANTS]> = OnceLock::new();
    LUTS.get_or_init(|| {
        type LutParams = ([f64; 3], f64, f64, f64, [f64; 3]);
        const PARAMS: [LutParams; LIGHTING_VARIANTS] = [
            ([1.18, 1.02, 0.80], 1.15, 0.50, 0.90, [6.0, 2.0, -4.0]),
            ([0.82, 1.00, 1.20], 0.90, 0.50, 1.20, [-4.0, 2.0, 8.0]),
            ([0.88, 0.78, 0.68], 1.10, 0.45, 1.15, [8.0, 6.0, 5.0]),
        ];
        std::array::from_fn(|v| {
            let (gains, contrast, pivot, gamma, bias) = PARAMS[v];
            std::array::from_fn(|ch| {
                std::array::from_fn(|val| {
                    let g = pow(val as f64 / 255.0, gamma);
                    let c = ((g - pivot) * contrast + pivot) * gains[ch] + bias[ch] / 255.0;
                    let out = (c * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                    // Preserve non-zero dark foreground channels above pure black so lighting shift
                    // never masquerades as a blackout occlusion mask.
                    if val >= 16 && out < 4 { 4 } else { out }
                })
            })
        })
    })
}

/// Applies a deterministic zero-`libm` warm/cool/contrast/gamma RGB lighting & palette shift to `frame`.
pub fn apply_lighting_shift(frame: &Image, variant: usize) -> Image {
    let lut = &lighting_luts()[variant % LIGHTING_VARIANTS];
    let mut data = vec![0u8; frame.data.len()];
    for (dst, src) in data.as_chunks_mut::<3>().0.iter_mut().zip(frame.data.as_chunks::<3>().0) {
        dst[0] = lut[0][src[0] as usize];
        dst[1] = lut[1][src[1] as usize];
        dst[2] = lut[2][src[2] as usize];
    }
    Image { width: frame.width, height: frame.height, data }
}

struct ReadinessSuite<'a> {
    env_name: String,
    env_tag: u64,
    num_classes: usize,
    cfg: &'a OmniReadinessConfig,
}

impl<'a> ReadinessSuite<'a> {
    fn episodes(
        &self,
        resolution: [u32; 2],
        horizon: usize,
        domain: u64,
        force_neutral_at: Option<usize>,
    ) -> Result<Vec<GroundTruthEpisode>> {
        let spec = EpisodeSpec {
            env_name: &self.env_name,
            env_tag: self.env_tag,
            context_len: self.cfg.context_len,
            resolution,
            seed: self.cfg.seed,
            policy: &self.cfg.policy,
            continuous: self.cfg.continuous.then_some(true),
        };
        (0..self.cfg.episodes)
            .into_par_iter()
            .map(|i| {
                spec.episode(
                    i,
                    [domain, domain ^ 0xA55A_0001],
                    horizon,
                    Targets::Readiness { force_neutral_at },
                )
                .map_err(env_err)
            })
            .collect()
    }

    fn eval_lighting<E: OmniEntry + ?Sized>(
        &self,
        episodes: &[GroundTruthEpisode],
        entry: &mut E,
    ) -> Result<LightingSummary> {
        let (mut clean_eval, mut stream_clean_eval, mut shifted_eval) = (
            Evaluator::new(self.num_classes),
            Evaluator::new(self.num_classes),
            Evaluator::new(self.num_classes),
        );
        let (mut clean_gt, mut shifted_gt) = (0usize, 0usize);
        for (ep_idx, ep) in episodes.iter().enumerate() {
            entry.reset(&ep.ctx)?;
            clean_gt += score_static_frames(
                entry,
                context_pairs(ep),
                self.num_classes,
                self.cfg.resolution,
                &mut clean_eval,
            )?
            .2;
            for ((action, step), boxes) in ep.actions.iter().zip(&ep.steps).zip(&ep.step_boxes) {
                let dets = entry.step_observe(&step.frame, Some(action))?;
                add_scored_frame(&mut stream_clean_eval, &dets, boxes, self.num_classes, self.cfg.resolution);
            }
            entry.reset(&ep.ctx)?;
            for (t, ((action, step), boxes)) in
                ep.actions.iter().zip(&ep.steps).zip(&ep.step_boxes).enumerate()
            {
                let dets =
                    entry.step_observe(&apply_lighting_shift(&step.frame, ep_idx + t), Some(action))?;
                shifted_gt +=
                    add_scored_frame(&mut shifted_eval, &dets, boxes, self.num_classes, self.cfg.resolution);
            }
        }
        let (clean_map50, stream_clean_map50, shifted_map50) =
            (eval_map50(&clean_eval), eval_map50(&stream_clean_eval), eval_map50(&shifted_eval));
        let retention = if stream_clean_map50 > 1e-6 {
            clean_f64((shifted_map50 / stream_clean_map50).clamp(0.0, 1.0))
        } else {
            0.0
        };
        Ok(LightingSummary {
            clean_map50,
            clean_gt,
            stream_clean_map50,
            shifted_map50,
            shifted_gt,
            retention,
        })
    }

    fn eval_occlusion<E: OmniEntry + ?Sized>(&self, gaps: &[u32], entry: &mut E) -> Result<OcclusionSummary> {
        let max_gap = gaps.iter().copied().max().unwrap_or(1) as usize;
        let episodes =
            self.episodes(self.cfg.resolution, OCCLUSION_PRE_VISIBLE + max_gap, 0x52EA_2002, None)?;
        let run = |e: &mut dyn OmniEntry| {
            run_blackout_gaps(self.cfg.resolution, self.num_classes, gaps, &episodes, e)
        };
        let (per_gap, total_gt) =
            run_blackout_gaps(self.cfg.resolution, self.num_classes, gaps, &episodes, entry)?;
        let (tracker_gaps, _) = run(&mut DetectorKalmanTrackerEntry::new())?;
        let (stateless_gaps, _) = run(&mut StatelessOracleVisionEntry::new())?;
        let (entry_mean, tracker_mean, stateless_mean) = (
            mean_f64(&per_gap, |&(_, v)| v),
            mean_f64(&tracker_gaps, |&(_, v)| v),
            mean_f64(&stateless_gaps, |&(_, v)| v),
        );
        Ok(OcclusionSummary {
            per_gap,
            entry_mean,
            tracker_mean,
            stateless_mean,
            vs_tracker_delta: clean_f64(entry_mean - tracker_mean),
            total_gt,
        })
    }

    fn eval_passive<E: OmniEntry + ?Sized>(
        &self,
        episodes: &[GroundTruthEpisode],
        entry: &mut E,
    ) -> Result<PassiveSummary> {
        let (mut obs_eval, mut forecast_eval) =
            (Evaluator::new(self.num_classes), Evaluator::new(self.num_classes));
        let (mut obs_gt, mut forecast_gt) = (0usize, 0usize);
        for ep in episodes {
            let p_ctx = passive_context(&ep.ctx);
            entry.reset(&p_ctx)?;
            for (step, boxes) in ep.steps.iter().zip(&ep.step_boxes) {
                let dets = entry.step_observe(&step.frame, None)?;
                obs_gt +=
                    add_scored_frame(&mut obs_eval, &dets, boxes, self.num_classes, self.cfg.resolution);
            }
            entry.reset(&p_ctx)?;
            let neutral = p_ctx.action_space.default_action();
            for boxes in &ep.neutral_forecast_boxes {
                let out = entry.step_rollout(&neutral)?;
                validate_latency("step_rollout", out.step_ms)?;
                forecast_gt += add_scored_frame(
                    &mut forecast_eval,
                    &out.anticipated_detections,
                    boxes,
                    self.num_classes,
                    self.cfg.resolution,
                );
            }
        }
        let (obs_map50, forecast_map50) = (eval_map50(&obs_eval), eval_map50(&forecast_eval));
        Ok(PassiveSummary {
            obs_map50,
            obs_gt,
            forecast_map50,
            forecast_gt,
            combined_map50: clean_f64(0.5 * (obs_map50 + forecast_map50)),
        })
    }

    fn eval_scene_cut<E: OmniEntry + ?Sized>(&self, entry: &mut E) -> Result<SceneCutSummary> {
        let cut_step = 2.min(self.cfg.eval_steps - 1);
        let host_eps = self.episodes(self.cfg.resolution, self.cfg.eval_steps, 0x52EA_4001, None)?;
        let donor_eps =
            self.episodes(self.cfg.resolution, self.cfg.eval_steps, 0x52EA_4002, Some(cut_step))?;
        let (mut donor_eval, mut post_eval, mut total_gt) =
            (Evaluator::new(self.num_classes), Evaluator::new(self.num_classes), 0usize);
        for (host, donor) in host_eps.iter().zip(&donor_eps) {
            let donor_truths = frame_boxes_to_truths(&donor.step_boxes[cut_step], self.cfg.resolution);
            total_gt += donor_truths.len();
            for (prefix, eval) in [(donor, &mut donor_eval), (host, &mut post_eval)] {
                entry.reset(&prefix.ctx)?;
                for t in 0..cut_step {
                    entry.step_observe(&prefix.steps[t].frame, Some(&prefix.actions[t]))?;
                }
                let dets = entry.step_observe(&donor.steps[cut_step].frame, None)?;
                eval.add_image(
                    &sanitize_detections(&dets, self.num_classes, self.cfg.resolution),
                    &donor_truths,
                );
            }
        }
        let (donor_clean_map50, post_cut_map50) = (eval_map50(&donor_eval), eval_map50(&post_eval));
        Ok(SceneCutSummary {
            donor_clean_map50,
            post_cut_map50,
            drop_map50: clean_f64((donor_clean_map50 - post_cut_map50).max(0.0)),
            total_gt,
        })
    }

    fn eval_resolution<E: OmniEntry + ?Sized>(&self, entry: &mut E) -> Result<Vec<ResolutionScalingRow>> {
        let mut out = Vec::with_capacity(self.cfg.resolutions.len());
        for &res in &self.cfg.resolutions {
            let episodes = self.episodes(res, self.cfg.eval_steps, 0x52EA_5000, None)?;
            let (mut ev, mut ms_sum, mut count) = (Evaluator::new(self.num_classes), 0.0f64, 0u64);
            for ep in &episodes {
                entry.reset(&ep.ctx)?;
                let (ms, n, _) =
                    score_static_frames(entry, context_pairs(ep), self.num_classes, res, &mut ev)?;
                (ms_sum, count) = (ms_sum + ms, count + n);
            }
            let detect_ms =
                if count > 0 { clean_f64(folo_api::json::round_ms(ms_sum / count as f64)) } else { 0.0 };
            out.push((res, eval_map50(&ev), detect_ms));
        }
        Ok(out)
    }
}

/// Evaluates any [`OmniEntry`] across the unified 8-capability real-world readiness suite and returns a
/// deterministic, strictly finite, 128-bit fingerprinted [`OmniRealWorldScorecard`].
pub fn evaluate_omni_readiness<E: OmniEntry + ?Sized>(
    cfg: &OmniReadinessConfig,
    entry: &mut E,
) -> Result<OmniRealWorldScorecard> {
    cfg.validate()?;
    let env_name = cfg.canonical_env_name()?;
    let classes = env_entity_classes(&env_name)
        .ok_or_else(|| OmniBenchError::Config(format!("missing entity classes for {env_name:?}")))?;
    let suite =
        ReadinessSuite { env_tag: env_domain_tag(&env_name), env_name, num_classes: classes.len(), cfg };
    let gaps = cfg.sorted_occlusion_gaps();

    let unseen_eps = suite.episodes(cfg.resolution, cfg.eval_steps, 0x52EA_1001, None)?;
    let lighting = suite.eval_lighting(&unseen_eps, entry)?;
    let passive = suite.eval_passive(&unseen_eps, entry)?;
    drop(unseen_eps);

    let occlusion = suite.eval_occlusion(&gaps, entry)?;
    let scene_cut = suite.eval_scene_cut(entry)?;
    let resolution_scaling = suite.eval_resolution(entry)?;

    let capabilities = build_capabilities(&lighting, &occlusion, &passive, &scene_cut, &resolution_scaling);
    let mut scorecard = OmniRealWorldScorecard {
        engine_version: OMNI_READINESS_ENGINE_VERSION,
        entry_name: entry.name().to_string(),
        capabilities,
        unseen_lighting_retention: lighting.retention,
        sustained_occlusion_map50: occlusion.per_gap,
        passive_action_free_map50: passive.combined_map50,
        scene_cut_drop_map50: scene_cut.drop_map50,
        resolution_scaling,
        vs_tracker_delta_map50: occlusion.vs_tracker_delta,
        fingerprint: String::new(),
    };
    scorecard.fingerprint = compute_readiness_fingerprint(cfg, &suite.env_name, &gaps, &scorecard);
    crate::ensure!(
        scorecard.is_finite(),
        OmniBenchError::Entry("omni readiness scorecard contains a non-finite floating-point value".into()),
    );
    Ok(scorecard)
}

fn context_pairs(ep: &GroundTruthEpisode) -> impl Iterator<Item = (&Image, &[folo_data::world::FrameBox])> {
    ep.ctx.context_frames.iter().zip(ep.context_boxes.iter().map(Vec::as_slice))
}

fn run_blackout_gaps<E: OmniEntry + ?Sized>(
    resolution: [u32; 2],
    num_classes: usize,
    gaps: &[u32],
    episodes: &[GroundTruthEpisode],
    entry: &mut E,
) -> Result<(Vec<(u32, f64)>, usize)> {
    let blackout = Image::new(resolution[0], resolution[1], [0, 0, 0]);
    let mut evals: Vec<Evaluator> = gaps.iter().map(|_| Evaluator::new(num_classes)).collect();
    let mut total_gt = 0usize;
    'episode: for ep in episodes {
        entry.reset(&ep.ctx)?;
        for t in 0..OCCLUSION_PRE_VISIBLE {
            entry.step_observe(&ep.steps[t].frame, Some(&ep.actions[t]))?;
            if ep.steps[t].done != DoneFlag::Running {
                continue 'episode;
            }
        }
        for (b, ((action, step), boxes)) in
            ep.actions.iter().zip(&ep.steps).zip(&ep.step_boxes).skip(OCCLUSION_PRE_VISIBLE).enumerate()
        {
            let dets = entry.step_observe(&blackout, Some(action))?;
            let clean = sanitize_detections(&dets, num_classes, resolution);
            let truths = frame_boxes_to_truths(boxes, resolution);
            let step_1based = (b + 1) as u32;
            for (gi, &gap) in gaps.iter().enumerate() {
                if step_1based <= gap {
                    evals[gi].add_image(&clean, &truths);
                }
            }
            total_gt += truths.len();
            if step.done != DoneFlag::Running {
                break;
            }
        }
    }
    Ok((gaps.iter().zip(&evals).map(|(&gap, ev)| (gap, eval_map50(ev))).collect(), total_gt))
}

fn grade(samples: usize, ready: bool, partial: bool) -> ReadinessGrade {
    match (samples, ready, partial) {
        (0, _, _) => ReadinessGrade::NotEvaluated,
        (_, true, _) => ReadinessGrade::Ready,
        (_, _, true) => ReadinessGrade::Partial,
        _ => ReadinessGrade::Weak,
    }
}

fn grade_map(samples: usize, map: f64, ready: f64, partial: f64) -> ReadinessGrade {
    grade(samples, map >= ready, map >= partial)
}

fn build_capabilities(
    l: &LightingSummary,
    o: &OcclusionSummary,
    p: &PassiveSummary,
    s: &SceneCutSummary,
    res: &[ResolutionScalingRow],
) -> Vec<CapabilityScore> {
    let has_clean = l.stream_clean_map50 > 1e-6;
    let (res_grade, res_min, res_base, res_notes) = if res.len() < 2 {
        let m = res.first().map_or(0.0, |&(_, v, _)| clean_f64(v));
        let notes = res.first().map_or_else(
            || "no resolutions configured".to_string(),
            |&(r, v, _)| format!("{}x{}={v:.3} (need >= 2 resolutions to grade scaling)", r[0], r[1]),
        );
        (ReadinessGrade::NotEvaluated, m, None, notes)
    } else {
        let min_m = res.iter().map(|&(_, m, _)| m).fold(f64::INFINITY, f64::min);
        let scale_change = clean_f64(res.last().unwrap().1 - res[0].1);
        let per_res =
            res.iter().map(|(r, m, _)| format!("{}x{}={m:.3}", r[0], r[1])).collect::<Vec<_>>().join(" ");
        (
            grade_map(res.len(), min_m, 0.75, 0.45),
            clean_f64(min_m),
            Some(res[0].1),
            format!("{per_res} scale_change={scale_change:+.3}"),
        )
    };
    macro_rules! cap_rows {
        ($($cap:literal, $q:literal => $gr:expr, $pm:expr, $bm:expr, $notes:expr;)*) => { vec![$({
            let bm: Option<f64> = $bm;
            CapabilityScore {
                capability: $cap.into(), question: $q.into(), grade: $gr, primary_metric: $pm,
                baseline_metric: bm, delta: bm.map(|b| clean_f64($pm - b)), notes: $notes,
            }
        }),*] };
    }
    cap_rows! {
        "clean_detection", "Accurately detects objects on unseen clean frames?" =>
            grade_map(l.clean_gt, l.clean_map50, 0.80, 0.50), l.clean_map50, None, format!("clean detect_static mAP50={:.3}", l.clean_map50);
        "unseen_lighting", "Retains streaming detection accuracy under unseen lighting and palette shifts?" =>
            grade(l.shifted_gt, has_clean && l.retention >= 0.85 && l.shifted_map50 >= 0.50, has_clean && l.retention >= 0.60 && l.shifted_map50 >= 0.25),
            l.shifted_map50, Some(l.stream_clean_map50), format!("shifted={:.3} clean={:.3} retention={:.3}", l.shifted_map50, l.stream_clean_map50, l.retention);
        "sustained_occlusion", "Maintains object permanence across sustained multi-frame blackouts (prefix AP)?" =>
            grade_map(o.total_gt, o.entry_mean, 0.70, 0.35), o.entry_mean, Some(o.stateless_mean),
            format!("prefix mAP50: {}", o.per_gap.iter().map(|(g, m)| format!("g{g}={m:.3}")).collect::<Vec<_>>().join(" "));
        "passive_observation", "Tracks live streams passively without privileged action inputs?" =>
            grade_map(p.obs_gt, p.obs_map50, 0.75, 0.40), p.obs_map50, Some(l.clean_map50), format!("frames-only reset + step_observe(None) mAP50={:.3}", p.obs_map50);
        "passive_forecast", "Anticipates future boxes under neutral-action passive rollouts?" =>
            grade_map(p.forecast_gt, p.forecast_map50, 0.60, 0.25), p.forecast_map50, None, format!("frames-only reset + neutral step_rollout mAP50={:.3}", p.forecast_map50);
        "scene_cut_robustness", "Recovers cleanly on the first frame after an abrupt scene cut?" =>
            grade(s.total_gt, s.post_cut_map50 >= 0.75 && s.drop_map50 <= 0.10, s.post_cut_map50 >= 0.40 && s.drop_map50 <= 0.30),
            s.post_cut_map50, Some(s.donor_clean_map50), format!("first_frame_post_cut={:.3} clean_donor={:.3} drop={:.3}", s.post_cut_map50, s.donor_clean_map50, s.drop_map50);
        "resolution_scaling", "Maintains detection accuracy across multiple paired input resolutions?" =>
            res_grade, res_min, res_base, res_notes;
        "vs_detector_tracker", "Beats a simulator-truth-seeded Kalman detector+tracker on sustained occlusion?" =>
            grade(o.total_gt, o.vs_tracker_delta >= 0.05 && o.entry_mean >= 0.05, o.vs_tracker_delta >= -0.05 && o.entry_mean >= 0.05),
            o.entry_mean, Some(o.tracker_mean), format!("entry={:.3} tracker={:.3} delta={:+.3} (prefix blackout AP; action-conditioned steps)", o.entry_mean, o.tracker_mean, o.vs_tracker_delta);
    }
}

fn compute_readiness_fingerprint(
    cfg: &OmniReadinessConfig,
    env_name: &str,
    gaps: &[u32],
    sc: &OmniRealWorldScorecard,
) -> String {
    // Explicitly excludes wall-clock `detect_ms` from `resolution_scaling` so the fingerprint is
    // bit-identical across OS, machines, build profiles, and rayon thread counts.
    let mut h = Digest128::new(0x0A1B_52EA_D14E_0001);
    digest_write!(h;
        u32: OMNI_READINESS_ENGINE_VERSION, str: env_name, u32s: &cfg.resolution,
        list: &cfg.resolutions => |h, r| h.write_u32s(r),
        u64s: &[cfg.episodes as u64, cfg.context_len as u64, cfg.eval_steps as u64, gaps.len() as u64],
        u32s: gaps, policy: &cfg.policy, u64: cfg.seed, u8: u8::from(cfg.continuous), str: &sc.entry_name,
        list: &sc.capabilities => |h, cap| {
            digest_write!(*h; str: &cap.capability, str: cap.grade.as_str(), f64: cap.primary_metric, opt_f64s: &[cap.baseline_metric, cap.delta]);
        },
        f64s: &[sc.unseen_lighting_retention, sc.passive_action_free_map50, sc.scene_cut_drop_map50, sc.vs_tracker_delta_map50],
        list: &sc.sustained_occlusion_map50 => |h, &(g, m)| { h.write_u32(g); h.write_f64(m); },
        list: &sc.resolution_scaling => |h, &(res, m, _)| { h.write_u32s(&res); h.write_f64(m); }
    );
    h.finish_hex()
}
