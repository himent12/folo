//! Deterministic, resumable EMA running-scale task balancer ([`TaskBalanceState`]) between
//! Rectified Flow and current-frame detection losses in `Joint` mode (`adaptive_task_balance`).

use serde::{Deserialize, Serialize};

/// Lower clamp bound on the adaptive detection loss weight multiplier.
pub(crate) const TASK_BALANCE_MIN_SCALE: f32 = 0.5;
/// Upper clamp bound on the adaptive detection loss weight multiplier.
pub(crate) const TASK_BALANCE_MAX_SCALE: f32 = 2.5;
/// EMA smoothing decay `beta` applied to running flow and detection loss scales.
const TASK_BALANCE_EMA_DECAY: f64 = 0.95;
/// Minimum positive loss magnitude required to update running scales (avoids divide-by-zero on
/// empty-GT or VisionOnly steps).
const TASK_BALANCE_EPS: f64 = 1e-8;

/// Serializable EMA running-scale state balancing flow and detection losses in `Joint` training.
///
/// Anchors `init_ratio = flow_0 / det_0` on the first committed finite joint step so the dynamic
/// multiplier starts at exactly `1.0` (honoring the user's configured `det_loss_weight`) and
/// tracks relative convergence-rate drift:
///
/// ```text
/// det_scale = clamp((det_ema / flow_ema) * init_ratio, 0.5, 2.5)
///           = clamp((det_ema / det_0) / (flow_ema / flow_0), 0.5, 2.5)
/// ```
///
/// When flow converges faster than detection, `det_scale` rises smoothly toward `2.5` so detection
/// catches up; when detection converges faster than flow, `det_scale` eases smoothly toward `0.5`
/// so dynamics is never starved.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct TaskBalanceState {
    /// Exponential moving average of raw unscaled `flow` loss (stored as `f32` so JSON checkpoint
    /// round-trips are 100% bit-exact under default `serde_json`).
    pub flow_ema: f32,
    /// Exponential moving average of raw unscaled `det` loss.
    pub det_ema: f32,
    /// Anchored baseline ratio `flow_0 / det_0` from the first finite joint update.
    pub init_ratio: f32,
    /// Number of committed finite joint updates observed so far.
    pub updates: u64,
    /// Active clamped detection weight multiplier in `[0.5, 2.5]`.
    pub det_scale: f32,
}

impl Default for TaskBalanceState {
    fn default() -> Self {
        Self { flow_ema: 0.0, det_ema: 0.0, init_ratio: 1.0, updates: 0, det_scale: 1.0 }
    }
}

impl TaskBalanceState {
    /// Validate checkpoint-loaded fields for finiteness and valid bounds.
    pub(crate) fn is_valid(&self) -> bool {
        self.flow_ema.is_finite()
            && self.flow_ema >= 0.0
            && self.det_ema.is_finite()
            && self.det_ema >= 0.0
            && self.init_ratio.is_finite()
            && self.init_ratio > 0.0
            && self.det_scale.is_finite()
            && (TASK_BALANCE_MIN_SCALE..=TASK_BALANCE_MAX_SCALE).contains(&self.det_scale)
    }

    /// Update EMA running scales from one committed finite joint step's unscaled `(flow, det)`
    /// losses and recompute `det_scale` clamped strictly to `[0.5, 2.5]`.
    pub(crate) fn update(&mut self, flow_loss: f32, det_loss: f32) {
        let f = f64::from(flow_loss);
        let d = f64::from(det_loss);
        if !(f.is_finite() && d.is_finite() && f > TASK_BALANCE_EPS && d > TASK_BALANCE_EPS) {
            return;
        }
        if self.updates == 0 {
            self.flow_ema = flow_loss;
            self.det_ema = det_loss;
            self.init_ratio = (f / d).clamp(1e-4, 1e4) as f32;
            self.updates = 1;
            self.det_scale = 1.0;
            return;
        }
        let alpha = 1.0 - TASK_BALANCE_EMA_DECAY;
        let next_flow = TASK_BALANCE_EMA_DECAY * f64::from(self.flow_ema) + alpha * f;
        let next_det = TASK_BALANCE_EMA_DECAY * f64::from(self.det_ema) + alpha * d;
        self.flow_ema = next_flow as f32;
        self.det_ema = next_det as f32;
        self.updates = self.updates.saturating_add(1);
        let rel = (f64::from(self.det_ema) / f64::from(self.flow_ema).max(TASK_BALANCE_EPS))
            * f64::from(self.init_ratio);
        self.det_scale = (rel as f32).clamp(TASK_BALANCE_MIN_SCALE, TASK_BALANCE_MAX_SCALE);
    }
}

#[cfg(test)]
mod tests {
    use super::{TASK_BALANCE_MAX_SCALE, TASK_BALANCE_MIN_SCALE, TaskBalanceState};

    #[test]
    fn task_balance_tracks_relative_convergence_and_clamps_strictly() {
        let mut s = TaskBalanceState::default();
        assert_eq!(s.det_scale, 1.0);
        assert!(s.is_valid());

        // Step 1 anchors baseline -> exact 1.0.
        s.update(0.40, 4.0);
        assert_eq!(s.updates, 1);
        assert_eq!(s.det_scale, 1.0);

        // Non-finite / zero values are ignored safely.
        s.update(f32::NAN, 2.0);
        s.update(0.2, 0.0);
        assert_eq!(s.updates, 1);
        assert_eq!(s.det_scale, 1.0);

        // Flow drops 10x faster than det -> det_scale rises smoothly and clamps at 2.5.
        for _ in 0..80 {
            s.update(0.04, 3.6);
        }
        assert!(s.det_scale > 2.0 && s.det_scale <= TASK_BALANCE_MAX_SCALE);
        assert_eq!(s.det_scale, TASK_BALANCE_MAX_SCALE);

        // Now det drops much faster than flow -> det_scale eases down and clamps at 0.5.
        for _ in 0..200 {
            s.update(0.50, 0.20);
        }
        assert_eq!(s.det_scale, TASK_BALANCE_MIN_SCALE);

        // Serde round-trip + legacy empty JSON default compat.
        let json = serde_json::to_string(&s).unwrap();
        let back: TaskBalanceState = serde_json::from_str(&json).unwrap();
        assert_eq!(back, s);
        let legacy: TaskBalanceState = serde_json::from_str("{}").unwrap();
        assert_eq!(legacy, TaskBalanceState::default());
    }
}
