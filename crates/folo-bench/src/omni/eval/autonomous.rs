//! Unprivileged action-free autonomous rollout evaluation (Axis 3b).
//!
//! Resets each episode via [`OmniEntry::reset_passive`] (zero context actions) and rolls forward
//! using [`OmniEntry::step_rollout_autonomous`] (zero future ground-truth actions), scoring
//! anticipated detections against future ground-truth boxes, pixel/entity fidelity against future
//! frames, optional self-predicted actions against ground-truth future actions, and the oracle
//! action gap against Axis 3.

use folo_api::{OmniAutonomousWorldAxis, OmniForecastAxis};
use folo_data::world::{Action, ActionSpace};
use folo_vision::Evaluator;

use super::{
    GroundTruthEpisode, accumulate_rollout_frame_metrics, finalize_forecast_axes,
    finalize_rollout_frame_metrics, passive_context, sanitize_detections, validate_step_out,
};
use crate::omni::config::OmniBenchConfig;
use crate::omni::entries::frame_boxes_to_truths;
use crate::omni::{OmniBenchError, OmniEntry, Result};
use crate::world::eval::EntityStepCounts;
use crate::world::report::clean_f64;

#[derive(Default)]
struct ActionForecastAccum {
    seen_some: bool,
    seen_none: bool,
    disc_correct: u64,
    disc_total: u64,
    cont_abs_err_sum: f64,
    cont_elem_total: u64,
}

impl ActionForecastAccum {
    fn record(&mut self, space: &ActionSpace, gt: &Action, pred: Option<&Action>) -> Result<()> {
        let Some(pred) = pred else {
            self.seen_none = true;
            return Ok(());
        };
        self.seen_some = true;
        match (space, gt, pred) {
            (ActionSpace::Discrete { names }, Action::Discrete(gt_i), Action::Discrete(pred_i)) => {
                if (*pred_i as usize) >= names.len() {
                    return Err(OmniBenchError::Entry(format!(
                        "predicted_action Discrete({pred_i}) out of range 0..{}",
                        names.len()
                    )));
                }
                self.disc_total += 1;
                if pred_i == gt_i {
                    self.disc_correct += 1;
                }
                Ok(())
            }
            (ActionSpace::Continuous { dim, .. }, Action::Continuous(gt_v), Action::Continuous(pred_v)) => {
                if pred_v.len() != *dim || gt_v.len() != *dim {
                    return Err(OmniBenchError::Entry(format!(
                        "predicted_action Continuous len {} != expected dim {dim}",
                        pred_v.len()
                    )));
                }
                if !pred_v.iter().all(|v| v.is_finite()) {
                    return Err(OmniBenchError::Entry(
                        "predicted_action Continuous contains non-finite value".into(),
                    ));
                }
                for (&p, &g) in pred_v.iter().zip(gt_v) {
                    self.cont_abs_err_sum += (p as f64 - g as f64).abs();
                    self.cont_elem_total += 1;
                }
                Ok(())
            }
            _ => Err(OmniBenchError::Entry(format!(
                "predicted_action {pred:?} does not match action space {space:?}"
            ))),
        }
    }

    fn check_consistent(&self) -> Result<()> {
        if self.seen_some && self.seen_none {
            return Err(OmniBenchError::Entry(
                "inconsistent predicted_action: step_rollout_autonomous must emit Some(action) or None consistently"
                    .into(),
            ));
        }
        Ok(())
    }

    fn finalize(&self) -> (Option<f64>, Option<f64>) {
        let acc = (self.disc_total > 0).then(|| clean_f64(self.disc_correct as f64 / self.disc_total as f64));
        let mae = (self.cont_elem_total > 0)
            .then(|| clean_f64(self.cont_abs_err_sum / self.cont_elem_total as f64));
        (acc, mae)
    }
}

pub(super) fn evaluate_autonomous_rollouts<E: OmniEntry + ?Sized>(
    env_name: &str,
    cfg: &OmniBenchConfig,
    num_classes: usize,
    active_horizons: &[u32],
    gt_episodes: &[GroundTruthEpisode],
    entry: &mut E,
) -> Result<(Vec<OmniForecastAxis>, Option<OmniAutonomousWorldAxis>)> {
    if !cfg.eval_autonomous_forecast {
        return Ok((Vec::new(), None));
    }

    let horizon = cfg.horizon;
    let mut forecast_evals: Vec<Evaluator> =
        active_horizons.iter().map(|_| Evaluator::new(num_classes)).collect();
    let mut step_sums = vec![[0.0f64; 3]; horizon];
    let mut entity_counts = EntityStepCounts::default();
    let mut action_acc = ActionForecastAccum::default();
    let (mut seen_any_step, mut seen_frame_some, mut seen_frame_none) = (false, false, false);

    for ep in gt_episodes {
        let pctx = passive_context(&ep.ctx);
        entry.reset_passive(&pctx)?;
        let mut preds = Vec::with_capacity(horizon);
        for gt_action in &ep.actions {
            let Some(out) = entry.step_rollout_autonomous()? else {
                if seen_any_step {
                    return Err(OmniBenchError::Entry(
                        "inconsistent step_rollout_autonomous: returned Some on an earlier step and None later"
                            .into(),
                    ));
                }
                return Ok((Vec::new(), None));
            };
            seen_any_step = true;
            validate_step_out("step_rollout_autonomous", &out, cfg.resolution)?;
            if out.frame.is_some() {
                seen_frame_some = true;
            } else {
                seen_frame_none = true;
            }
            action_acc.record(&ep.ctx.action_space, gt_action, out.predicted_action.as_ref())?;
            preds.push(out);
        }
        if seen_frame_some && seen_frame_none {
            return Err(OmniBenchError::Entry(
                "inconsistent frame output: step_rollout_autonomous must emit Some(frame) or None consistently"
                    .into(),
            ));
        }
        action_acc.check_consistent()?;

        for (h, (pred, gt_boxes)) in preds.iter().zip(&ep.step_boxes).enumerate() {
            if let Ok(idx) = active_horizons.binary_search(&((h + 1) as u32)) {
                let clean = sanitize_detections(&pred.anticipated_detections, num_classes, cfg.resolution);
                forecast_evals[idx].add_image(&clean, &frame_boxes_to_truths(gt_boxes, cfg.resolution));
            }
        }

        if seen_frame_some {
            accumulate_rollout_frame_metrics(env_name, ep, &preds, &mut step_sums, &mut entity_counts)?;
        }
    }

    let autonomous_forecast = finalize_forecast_axes(active_horizons, &forecast_evals);
    let fm = finalize_rollout_frame_metrics(
        seen_frame_some,
        gt_episodes.len(),
        horizon,
        &step_sums,
        entity_counts,
    );
    let (action_forecast_accuracy, action_forecast_mae) = action_acc.finalize();

    let autonomous_world = OmniAutonomousWorldAxis {
        psnr_1: fm.psnr_1,
        psnr_mean: fm.psnr_mean,
        ssim_1: fm.ssim_1,
        ssim_mean: fm.ssim_mean,
        copy_last_delta_psnr: fm.copy_last_delta_psnr,
        entity_centroid_err: fm.entity_centroid_err,
        entity_f1: fm.entity_f1,
        action_forecast_accuracy,
        action_forecast_mae,
        oracle_gap_map50_h1: None,
        oracle_gap_map50_mean: None,
    };
    Ok((autonomous_forecast, Some(autonomous_world)))
}

pub(super) fn populate_autonomous_oracle_gap(
    aw: &mut OmniAutonomousWorldAxis,
    oracle_forecast: &[OmniForecastAxis],
    autonomous_forecast: &[OmniForecastAxis],
) {
    aw.oracle_gap_map50_h1 = oracle_forecast
        .iter()
        .find(|f| f.horizon == 1)
        .zip(autonomous_forecast.iter().find(|f| f.horizon == 1))
        .map(|(o, a)| clean_f64(o.map50 - a.map50));
    aw.oracle_gap_map50_mean = (!autonomous_forecast.is_empty()
        && oracle_forecast.len() == autonomous_forecast.len())
    .then(|| {
        let sum: f64 = oracle_forecast.iter().zip(autonomous_forecast).map(|(o, a)| o.map50 - a.map50).sum();
        clean_f64(sum / autonomous_forecast.len() as f64)
    });
}
