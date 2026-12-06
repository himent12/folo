//! Metric accumulators, step timing, and counterfactual action-contrast helpers for world evaluation.

use folo_api::{WorldEvalReport, WorldHorizonMetric};
use folo_data::Image;
use folo_data::world::{Action, ActionSpace, DoneFlag, motion_delta_error, motion_delta_l1, mse, psnr, ssim};

use super::MAX_EVAL_PSNR_DB;
use crate::error::Result;

pub(super) fn pair_actions(space: &ActionSpace, idx: usize) -> (Action, Action) {
    match space {
        ActionSpace::Discrete { names } => {
            if names.len() >= 3 {
                let a = 1 + (idx % (names.len() - 1));
                let b = 1 + ((idx + 1) % (names.len() - 1));
                (Action::Discrete(a as u32), Action::Discrete(b as u32))
            } else if names.len() == 2 {
                (Action::Discrete(0), Action::Discrete(1))
            } else {
                (Action::Discrete(0), Action::Discrete(0))
            }
        }
        ActionSpace::Continuous { dim, low, high, .. } => {
            let mut a = vec![0.0f32; *dim];
            let mut b = vec![0.0f32; *dim];
            let d = idx % (*dim).max(1);
            a[d] = low[d];
            b[d] = high[d];
            (Action::Continuous(a), Action::Continuous(b))
        }
    }
}

pub(super) fn contrasting_action(space: &ActionSpace, current: &Action) -> Option<Action> {
    match (space, current) {
        (ActionSpace::Discrete { names }, Action::Discrete(a)) if names.len() >= 2 => {
            Some(Action::Discrete((*a + 1) % (names.len() as u32)))
        }
        (ActionSpace::Continuous { dim, low, high, .. }, Action::Continuous(v)) if *dim >= 1 => {
            let mut alt = v.clone();
            let mid = 0.5 * (low[0] + high[0]);
            alt[0] = if v[0] >= mid { low[0] } else { high[0] };
            Some(Action::Continuous(alt))
        }
        _ => None,
    }
}

fn finite_psnr(a: &Image, b: &Image) -> Result<f64> {
    let raw = psnr(a, b)?;
    Ok(if raw.is_finite() { raw.clamp(0.0, MAX_EVAL_PSNR_DB) } else { MAX_EVAL_PSNR_DB })
}

pub(super) struct HorizonAccum {
    counts: Vec<u64>,
    non_finite: Vec<bool>,
    psnr_sum: Vec<f64>,
    ssim_sum: Vec<f64>,
    mse_sum: Vec<f64>,
    delta_l1_sum: Vec<f64>,
    motion_err_sum: Vec<f64>,
    cl_delta_sum: Vec<f64>,
}

impl HorizonAccum {
    pub(super) fn new(horizon: usize) -> Self {
        Self {
            counts: vec![0; horizon],
            non_finite: vec![false; horizon],
            psnr_sum: vec![0.0; horizon],
            ssim_sum: vec![0.0; horizon],
            mse_sum: vec![0.0; horizon],
            delta_l1_sum: vec![0.0; horizon],
            motion_err_sum: vec![0.0; horizon],
            cl_delta_sum: vec![0.0; horizon],
        }
    }

    pub(super) fn mark_non_finite(&mut self, h: usize) {
        self.non_finite[h] = true;
    }

    pub(super) fn add_step(
        &mut self,
        h: usize,
        ctx_last: &Image,
        pred_prev: &Image,
        pred: &Image,
        gt_prev: &Image,
        gt: &Image,
    ) -> Result<()> {
        let m = mse(pred, gt)?;
        let p = finite_psnr(pred, gt)?;
        let s = if m == 0.0 { 1.0 } else { ssim(pred, gt)? };
        let dl1 = motion_delta_l1(pred_prev, pred)?;
        let merr = motion_delta_error(pred_prev, pred, gt_prev, gt)?;
        let cl_p = finite_psnr(ctx_last, gt)?;

        self.counts[h] += 1;
        self.psnr_sum[h] += p;
        self.cl_delta_sum[h] += p - cl_p;
        self.ssim_sum[h] += s;
        self.mse_sum[h] += m;
        self.delta_l1_sum[h] += dl1;
        self.motion_err_sum[h] += merr;
        Ok(())
    }

    pub(super) fn mean_motion_delta_error(&self) -> f64 {
        let total_n: u64 = self.counts.iter().sum();
        if total_n == 0 {
            return 0.0;
        }
        self.motion_err_sum.iter().sum::<f64>() / (total_n as f64)
    }

    pub(super) fn finish_report(
        &self,
        acs_acc: f32,
        acs_div: f32,
        step_ms: f64,
        fps: f64,
        rd: &RewardDoneAccum,
    ) -> WorldEvalReport {
        let mut rollout = Vec::with_capacity(self.counts.len());
        let any_non_finite = self.non_finite.iter().any(|&b| b);
        for h in 0..self.counts.len() {
            let valid = !self.non_finite[h] && self.counts[h] > 0;
            let n = self.counts[h].max(1) as f64;
            let psnr_h = valid.then(|| (self.psnr_sum[h] / n) as f32);
            rollout.push(WorldHorizonMetric {
                horizon: (h + 1) as u32,
                psnr: psnr_h,
                ssim: if valid { (self.ssim_sum[h] / n) as f32 } else { 0.0 },
                mse: if valid { (self.mse_sum[h] / n) as f32 } else { 0.0 },
                delta_l1: if valid { (self.delta_l1_sum[h] / n) as f32 } else { 0.0 },
            });
        }
        let psnr_1step = rollout.first().and_then(|m| m.psnr);
        let ssim_1step = rollout.first().map_or(0.0, |m| m.ssim);
        let total_n: u64 = self.counts.iter().sum();
        let copy_last_delta_psnr = (!any_non_finite && total_n > 0)
            .then(|| (self.cl_delta_sum.iter().sum::<f64>() / total_n as f64) as f32);

        WorldEvalReport {
            psnr_1step,
            ssim_1step,
            copy_last_delta_psnr,
            acs_acc,
            acs_div,
            rollout,
            step_ms,
            fps,
            reward_mae: rd.reward_mae(),
            done_f1: rd.done_f1(),
        }
    }
}

#[derive(Default)]
pub(super) struct RewardDoneAccum {
    reward_n: u64,
    reward_non_finite: bool,
    reward_abs_sum: f64,
    done_n: u64,
    done_non_finite: bool,
    done_tp: u64,
    done_fp: u64,
    done_fn: u64,
}

impl RewardDoneAccum {
    pub(super) fn record(
        &mut self,
        pred_r: Option<f32>,
        gt_r: f32,
        pred_d: Option<Option<DoneFlag>>,
        gt_d: DoneFlag,
        gt_already_terminated: bool,
    ) {
        if let Some(pr) = pred_r {
            if pr.is_finite() && gt_r.is_finite() {
                self.reward_n += 1;
                self.reward_abs_sum += (f64::from(pr) - f64::from(gt_r)).abs();
            } else {
                self.reward_non_finite = true;
            }
        }
        if let Some(pd_opt) = pred_d
            && !gt_already_terminated
        {
            match pd_opt {
                Some(pd) => {
                    self.done_n += 1;
                    match (matches!(gt_d, DoneFlag::Terminated), matches!(pd, DoneFlag::Terminated)) {
                        (true, true) => self.done_tp += 1,
                        (false, true) => self.done_fp += 1,
                        (true, false) => self.done_fn += 1,
                        (false, false) => {}
                    }
                }
                None => {
                    self.done_non_finite = true;
                }
            }
        }
    }

    fn reward_mae(&self) -> Option<f32> {
        if self.reward_non_finite || self.reward_n == 0 {
            return None;
        }
        let mae = (self.reward_abs_sum / self.reward_n as f64) as f32;
        mae.is_finite().then_some(mae)
    }

    fn done_f1(&self) -> Option<f32> {
        if self.done_non_finite || self.done_n == 0 {
            return None;
        }
        let denom = 2 * self.done_tp + self.done_fp + self.done_fn;
        (denom > 0).then(|| (2 * self.done_tp) as f32 / (denom as f32))
    }
}

#[cfg(target_arch = "wasm32")]
pub(super) struct StepMark;

pub(super) struct StepTimer {
    total_ms: f64,
    steps: u64,
}

impl StepTimer {
    pub(super) fn new() -> Self {
        Self { total_ms: 0.0, steps: 0 }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn mark(&self) -> std::time::Instant {
        std::time::Instant::now()
    }

    #[cfg(target_arch = "wasm32")]
    pub(super) fn mark(&self) -> StepMark {
        StepMark
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn record(&mut self, start: std::time::Instant) {
        self.record_batch(start, 1);
    }

    #[cfg(target_arch = "wasm32")]
    pub(super) fn record(&mut self, start: StepMark) {
        self.record_batch(start, 1);
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn record_batch(&mut self, start: std::time::Instant, count: u64) {
        if count > 0 {
            self.total_ms += start.elapsed().as_secs_f64() * 1000.0;
            self.steps += count;
        }
    }

    #[cfg(target_arch = "wasm32")]
    pub(super) fn record_batch(&mut self, _start: StepMark, count: u64) {
        self.steps += count;
    }

    pub(super) fn summary(&self) -> (f64, f64) {
        if self.steps == 0 || self.total_ms <= 0.0 {
            return (0.0, 0.0);
        }
        let step_ms = self.total_ms / self.steps as f64;
        (step_ms, 1000.0 / step_ms)
    }
}
