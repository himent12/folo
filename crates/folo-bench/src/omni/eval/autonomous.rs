//! Unprivileged action-free autonomous rollout evaluation (Axis 3b).
//!
//! Resets each episode via [`OmniEntry::reset_passive`] (zero context actions) and rolls forward
//! using [`OmniEntry::step_rollout_autonomous`] (zero future ground-truth actions), scoring
//! anticipated detections against future ground-truth boxes, pixel/entity fidelity against future
//! frames, optional self-predicted actions against ground-truth future actions, and the oracle
//! action gap against Axis 3.

use super::{GroundTruthEpisode, evaluate_rollouts};
use crate::omni::{OmniBenchError, OmniEntry, Result};
use crate::world::report::clean_f64;
use folo_api::{OmniAutonomousWorldAxis, OmniForecastAxis};
use folo_data::world::{Action, ActionSpace};

#[derive(Default)]
pub(super) struct ActionForecastAccum {
    seen_some: bool,
    seen_none: bool,
    disc_correct: u64,
    disc_total: u64,
    cont_abs_err_sum: f64,
    cont_elem_total: u64,
}

impl ActionForecastAccum {
    pub(super) fn record(&mut self, space: &ActionSpace, gt: &Action, pred: Option<&Action>) -> Result<()> {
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

    pub(super) fn check_consistent(&self) -> Result<()> {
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
    suite: &super::Suite<'_>,
    gt_episodes: &[GroundTruthEpisode],
    entry: &mut E,
) -> Result<(Vec<OmniForecastAxis>, Option<OmniAutonomousWorldAxis>)> {
    if !suite.cfg.eval_autonomous_forecast {
        return Ok((Vec::new(), None));
    }

    let mut action_acc = ActionForecastAccum::default();
    let Some(rollout) = evaluate_rollouts(suite, gt_episodes, entry, Some(&mut action_acc))? else {
        return Ok((Vec::new(), None));
    };
    let fm = rollout.frames;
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
    Ok((rollout.forecast, Some(autonomous_world)))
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
