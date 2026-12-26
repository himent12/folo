//! Report types, summary aggregation, finite-float validation, and canonical fingerprinting for the
//! 4-axis world-model benchmark suite.

use folo_data::world::PolicyKind;
use serde::{Deserialize, Serialize};

use super::config::{WorldBenchConfig, policy_is_finite};
use super::{Result, WORLD_BENCH_ENGINE_VERSION, WorldBenchError};

/// Standard horizon step anchors surfaced in [`HorizonMetrics::anchors`] (for all anchors `<= horizon`).
pub const HORIZON_ANCHORS: [u32; 5] = [1, 4, 8, 16, 32];

/// Normalizes `-0.0` to `+0.0` so JSON formatting and bit-level fingerprints are canonical.
#[inline]
pub(crate) fn clean_f64(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

/// Returns `true` iff every element in `xs` is finite (NaN-safe).
#[inline]
pub(crate) fn all_finite(xs: &[f64]) -> bool {
    xs.iter().all(|v| v.is_finite())
}

/// Returns `true` iff every `Some` element in `xs` is finite (NaN-safe).
#[inline]
pub(crate) fn all_opt_finite(xs: &[Option<f64>]) -> bool {
    xs.iter().flatten().all(|v| v.is_finite())
}

/// Canonical macro-mean across `xs` (returns `0.0` when `xs` is empty).
#[inline]
pub(crate) fn mean_f64<T>(xs: &[T], f: impl Fn(&T) -> f64) -> f64 {
    if xs.is_empty() { 0.0 } else { clean_f64(xs.iter().map(f).sum::<f64>() / xs.len() as f64) }
}

/// Canonical macro-mean across `Some` values produced by `f` over `xs`.
#[inline]
pub(crate) fn mean_opt_f64<T>(xs: &[T], f: impl Fn(&T) -> Option<f64>) -> Option<f64> {
    let (sum, count) = xs.iter().filter_map(f).fold((0.0, 0u64), |(s, c), v| (s + v, c + 1));
    (count > 0).then(|| clean_f64(sum / count as f64))
}

/// Metrics at a single autoregressive rollout step `h` (`1..=H`) averaged across episodes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HorizonStepMetrics {
    /// 1-based rollout step index (`h = 1..=H`).
    pub step: u32,
    /// Mean PSNR (dB) between predicted and ground-truth frame, capped at [`super::MAX_PSNR_DB`].
    pub psnr: f64,
    /// Mean windowed 7×7 SSIM between predicted and ground-truth frame (`1.0` for exact match).
    pub ssim: f64,
    /// Mean pixel L1 error in `[0.0, 1.0]`.
    pub l1: f64,
    /// Mean pixel MSE in `[0.0, 1.0]`.
    pub mse: f64,
    /// Mean temporal pixel L1 delta between consecutive predicted frames (`pred[h-1] -> pred[h]`).
    pub motion_delta_l1: f64,
    /// Mean absolute error between predicted temporal delta and ground-truth temporal delta.
    pub motion_delta_error: f64,
    /// Mean finite PSNR (dB) of the copy-last-context-frame baseline against ground truth at step `h`.
    pub copy_last_psnr: f64,
    /// Mean PSNR gain over copying the last context frame (`psnr - copy_last_psnr`).
    pub copy_last_delta_psnr: f64,
}

impl HorizonStepMetrics {
    fn as_f64s(&self) -> [f64; 8] {
        [
            self.psnr,
            self.ssim,
            self.l1,
            self.mse,
            self.motion_delta_l1,
            self.motion_delta_error,
            self.copy_last_psnr,
            self.copy_last_delta_psnr,
        ]
    }

    /// Returns `true` if every floating-point field is finite.
    pub fn is_finite(&self) -> bool {
        self.as_f64s().into_iter().all(f64::is_finite)
    }
}

/// Axis 1 — Horizon Decay & Motion Fidelity across steps `1..=H`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HorizonMetrics {
    /// Per-step metrics for every rollout step `h = 1..=H`.
    pub steps: Vec<HorizonStepMetrics>,
    /// Summary anchor steps (`h` in `[1, 4, 8, 16, 32]` with `h <= H`).
    pub anchors: Vec<HorizonStepMetrics>,
    /// Mean PSNR (dB) across all horizon steps `1..=H`.
    pub mean_psnr: f64,
    /// Mean SSIM across all horizon steps `1..=H`.
    pub mean_ssim: f64,
    /// Mean pixel L1 error across all horizon steps `1..=H`.
    pub mean_l1: f64,
    /// Mean pixel MSE across all horizon steps `1..=H`.
    pub mean_mse: f64,
    /// Mean predicted temporal delta L1 across all horizon steps `1..=H`.
    pub mean_motion_delta_l1: f64,
    /// Mean temporal delta error against ground truth across all horizon steps `1..=H`.
    pub mean_motion_delta_error: f64,
    /// Mean copy-last baseline PSNR (dB) across all horizon steps `1..=H`.
    pub mean_copy_last_psnr: f64,
    /// Mean PSNR gain over copy-last (`mean_psnr - mean_copy_last_psnr`) across all horizon steps `1..=H`.
    pub mean_copy_last_delta_psnr: f64,
}

impl HorizonMetrics {
    fn means(&self) -> [f64; 8] {
        [
            self.mean_psnr,
            self.mean_ssim,
            self.mean_l1,
            self.mean_mse,
            self.mean_motion_delta_l1,
            self.mean_motion_delta_error,
            self.mean_copy_last_psnr,
            self.mean_copy_last_delta_psnr,
        ]
    }

    /// Builds [`HorizonMetrics`] from a non-empty list of per-step metrics in step order `1..=H`.
    pub(crate) fn from_steps(steps: Vec<HorizonStepMetrics>) -> Self {
        let n = steps.len().max(1) as f64;
        let anchors = steps.iter().filter(|s| HORIZON_ANCHORS.contains(&s.step)).cloned().collect();
        let mut sums = [0.0f64; 8];
        for s in &steps {
            for (acc, v) in sums.iter_mut().zip(s.as_f64s()) {
                *acc += v;
            }
        }
        let m = sums.map(|v| clean_f64(v / n));
        Self {
            steps,
            anchors,
            mean_psnr: m[0],
            mean_ssim: m[1],
            mean_l1: m[2],
            mean_mse: m[3],
            mean_motion_delta_l1: m[4],
            mean_motion_delta_error: m[5],
            mean_copy_last_psnr: m[6],
            mean_copy_last_delta_psnr: m[7],
        }
    }

    /// Returns `true` if every floating-point field is finite.
    pub fn is_finite(&self) -> bool {
        self.steps.iter().all(HorizonStepMetrics::is_finite)
            && self.anchors.iter().all(HorizonStepMetrics::is_finite)
            && self.means().into_iter().all(f64::is_finite)
    }
}

/// Axis 2 — Counterfactual Action Sensitivity (ACS).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CounterfactualMetrics {
    /// Total number of paired counterfactual branches configured and evaluated.
    pub pairs: u32,
    /// Number of pairs whose ground-truth branches diverged (`gt_div > 0.0`) and were eligible for ACS accuracy.
    pub eligible_pairs: u32,
    /// Rollout length in steps per branch.
    pub horizon: u32,
    /// Fraction of eligible pairs where `L1(pred_1, gt_1) + L1(pred_2, gt_2) < L1(pred_1, gt_2) + L1(pred_2, gt_1)`.
    /// Absent (`None`) when `eligible_pairs == 0`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub acs_accuracy: Option<f64>,
    /// Mean pixel L1 divergence between the entry's paired rollouts (`pred_1` vs `pred_2`).
    pub acs_divergence: f64,
    /// Mean pixel L1 divergence between the ground-truth paired rollouts (`gt_1` vs `gt_2`).
    pub gt_divergence: f64,
    /// Ratio `acs_divergence / gt_divergence` (`0.0` when `gt_divergence == 0.0`).
    pub divergence_ratio: f64,
}

impl CounterfactualMetrics {
    /// Returns `true` if every floating-point field is finite.
    pub fn is_finite(&self) -> bool {
        self.acs_accuracy.is_none_or(f64::is_finite)
            && all_finite(&[self.acs_divergence, self.gt_divergence, self.divergence_ratio])
    }
}

/// Axis 3 — Entity Tracking & Object Permanence.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EntityTrackingMetrics {
    /// Mean Euclidean centroid error in pixels across entity observations visible in both GT and prediction.
    /// Absent (`None`) when `matched_samples == 0` so collapsed blank predictions never score `0.0` px.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_centroid_err_px: Option<f64>,
    /// Precision of predicted entity presence (`TP / (TP + FP)`).
    pub presence_precision: f64,
    /// Recall of predicted entity presence (`TP / (TP + FN)`).
    pub presence_recall: f64,
    /// F1 score of object presence vs vanishing/hallucinating (`2 * TP / (2 * TP + FP + FN)`).
    pub presence_accuracy: f64,
    /// Number of active/visible entity-step observations evaluated (`TP + FN`).
    pub tracked_samples: u64,
    /// Number of entity-step observations matched in both GT and prediction (`TP`).
    pub matched_samples: u64,
}

impl EntityTrackingMetrics {
    /// Returns `true` if every floating-point field is finite.
    pub fn is_finite(&self) -> bool {
        self.mean_centroid_err_px.is_none_or(f64::is_finite)
            && all_finite(&[self.presence_precision, self.presence_recall, self.presence_accuracy])
    }
}

/// Axis 4 — Reward & Done Calibration (populated when the entry emits rewards and/or done flags).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RewardDoneMetrics {
    /// Number of rollout steps on which the entry emitted a reward prediction.
    pub reward_samples: u64,
    /// Number of reward-predicted steps whose ground-truth reward was non-zero.
    pub nonzero_reward_samples: u64,
    /// Number of rollout steps on which the entry emitted a done prediction.
    pub done_samples: u64,
    /// Mean absolute reward error.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reward_mae: Option<f64>,
    /// Root mean squared reward error.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reward_rmse: Option<f64>,
    /// Sign agreement accuracy on steps with non-zero ground-truth reward.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nonzero_reward_sign_acc: Option<f64>,
    /// Precision of natural terminal (`DoneFlag::Terminated`) predictions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub done_precision: Option<f64>,
    /// Recall of natural terminal (`DoneFlag::Terminated`) predictions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub done_recall: Option<f64>,
    /// F1 score of natural terminal (`DoneFlag::Terminated`) predictions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub done_f1: Option<f64>,
}

impl RewardDoneMetrics {
    fn as_opt_f64s(&self) -> [Option<f64>; 6] {
        [
            self.reward_mae,
            self.reward_rmse,
            self.nonzero_reward_sign_acc,
            self.done_precision,
            self.done_recall,
            self.done_f1,
        ]
    }

    /// Returns `true` if every present floating-point field is finite.
    pub fn is_finite(&self) -> bool {
        all_opt_finite(&self.as_opt_f64s())
    }
}

/// Complete 4-axis benchmark report for one environment (`arena`, `breakout`, or `drive`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorldEnvReport {
    /// Canonical environment name (`"arena"`, `"breakout"`, or `"drive"`).
    pub env: String,
    /// Name of the evaluated entry.
    pub entry_name: String,
    /// Frame `[width, height]` in pixels.
    pub resolution: [u32; 2],
    /// Number of episodes evaluated.
    pub episodes: u32,
    /// Axis 1 — horizon decay and motion fidelity.
    pub horizon: HorizonMetrics,
    /// Axis 2 — counterfactual action sensitivity.
    pub counterfactual: CounterfactualMetrics,
    /// Axis 3 — colour-signature entity tracking and object permanence.
    pub entity_tracking: EntityTrackingMetrics,
    /// Axis 4 — reward and done calibration (absent when entry emits neither rewards nor dones).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reward_done: Option<RewardDoneMetrics>,
}

impl WorldEnvReport {
    /// Returns `true` if every floating-point field in this environment report is finite.
    pub fn is_finite(&self) -> bool {
        self.horizon.is_finite()
            && self.counterfactual.is_finite()
            && self.entity_tracking.is_finite()
            && self.reward_done.as_ref().is_none_or(RewardDoneMetrics::is_finite)
    }
}

/// Aggregate summary across all environments evaluated in a [`WorldBenchReport`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorldBenchSummary {
    /// Macro-average horizon mean PSNR (dB) across environments.
    pub mean_psnr: f64,
    /// Macro-average horizon mean SSIM across environments.
    pub mean_ssim: f64,
    /// Macro-average horizon mean L1 error across environments.
    pub mean_l1: f64,
    /// Macro-average horizon mean MSE across environments.
    pub mean_mse: f64,
    /// Macro-average predicted temporal delta L1 across environments.
    pub mean_motion_delta_l1: f64,
    /// Macro-average temporal delta error across environments.
    pub mean_motion_delta_error: f64,
    /// Macro-average copy-last baseline PSNR (dB) across environments.
    pub mean_copy_last_psnr: f64,
    /// Macro-average PSNR gain over copy-last across environments.
    pub mean_copy_last_delta_psnr: f64,
    /// Macro-average counterfactual action-sensitivity accuracy across environments with eligible pairs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub acs_accuracy: Option<f64>,
    /// Macro-average counterfactual rollout divergence across environments.
    pub acs_divergence: f64,
    /// Macro-average ground-truth counterfactual divergence across environments.
    pub gt_divergence: f64,
    /// Aggregate ratio `acs_divergence / gt_divergence` (`0.0` when `gt_divergence == 0.0`).
    pub divergence_ratio: f64,
    /// Macro-average entity centroid error (pixels) across environments with at least one matched entity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_centroid_err_px: Option<f64>,
    /// Macro-average entity presence F1 across environments.
    pub presence_accuracy: f64,
    /// Total active entity-step observations evaluated across all environments.
    pub tracked_samples: u64,
    /// Macro-average reward MAE across environments reporting rewards.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reward_mae: Option<f64>,
    /// Macro-average reward RMSE across environments reporting rewards.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reward_rmse: Option<f64>,
    /// Macro-average non-zero reward sign accuracy across environments with non-zero ground-truth rewards.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nonzero_reward_sign_acc: Option<f64>,
    /// Macro-average natural terminal (`DoneFlag::Terminated`) precision across environments reporting done flags.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub done_precision: Option<f64>,
    /// Macro-average natural terminal (`DoneFlag::Terminated`) recall across environments reporting done flags.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub done_recall: Option<f64>,
    /// Macro-average natural terminal (`DoneFlag::Terminated`) F1 across environments reporting done flags.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub done_f1: Option<f64>,
}

impl WorldBenchSummary {
    /// Computes the macro-average summary from per-environment reports.
    pub(crate) fn from_envs(envs: &[WorldEnvReport]) -> Self {
        let avg = |f: fn(&WorldEnvReport) -> f64| mean_f64(envs, f);
        let avg_opt = |f: fn(&WorldEnvReport) -> Option<f64>| mean_opt_f64(envs, f);
        let acs_divergence = avg(|e| e.counterfactual.acs_divergence);
        let gt_divergence = avg(|e| e.counterfactual.gt_divergence);
        let divergence_ratio =
            if gt_divergence > 0.0 { clean_f64(acs_divergence / gt_divergence) } else { 0.0 };

        Self {
            mean_psnr: avg(|e| e.horizon.mean_psnr),
            mean_ssim: avg(|e| e.horizon.mean_ssim),
            mean_l1: avg(|e| e.horizon.mean_l1),
            mean_mse: avg(|e| e.horizon.mean_mse),
            mean_motion_delta_l1: avg(|e| e.horizon.mean_motion_delta_l1),
            mean_motion_delta_error: avg(|e| e.horizon.mean_motion_delta_error),
            mean_copy_last_psnr: avg(|e| e.horizon.mean_copy_last_psnr),
            mean_copy_last_delta_psnr: avg(|e| e.horizon.mean_copy_last_delta_psnr),
            acs_accuracy: avg_opt(|e| e.counterfactual.acs_accuracy),
            acs_divergence,
            gt_divergence,
            divergence_ratio,
            mean_centroid_err_px: avg_opt(|e| e.entity_tracking.mean_centroid_err_px),
            presence_accuracy: avg(|e| e.entity_tracking.presence_accuracy),
            tracked_samples: envs.iter().map(|e| e.entity_tracking.tracked_samples).sum(),
            reward_mae: avg_opt(|e| e.reward_done.as_ref().and_then(|rd| rd.reward_mae)),
            reward_rmse: avg_opt(|e| e.reward_done.as_ref().and_then(|rd| rd.reward_rmse)),
            nonzero_reward_sign_acc: avg_opt(|e| {
                e.reward_done.as_ref().and_then(|rd| rd.nonzero_reward_sign_acc)
            }),
            done_precision: avg_opt(|e| e.reward_done.as_ref().and_then(|rd| rd.done_precision)),
            done_recall: avg_opt(|e| e.reward_done.as_ref().and_then(|rd| rd.done_recall)),
            done_f1: avg_opt(|e| e.reward_done.as_ref().and_then(|rd| rd.done_f1)),
        }
    }

    fn horizon_means(&self) -> [f64; 8] {
        [
            self.mean_psnr,
            self.mean_ssim,
            self.mean_l1,
            self.mean_mse,
            self.mean_motion_delta_l1,
            self.mean_motion_delta_error,
            self.mean_copy_last_psnr,
            self.mean_copy_last_delta_psnr,
        ]
    }

    fn reward_done_opts(&self) -> [Option<f64>; 6] {
        [
            self.reward_mae,
            self.reward_rmse,
            self.nonzero_reward_sign_acc,
            self.done_precision,
            self.done_recall,
            self.done_f1,
        ]
    }

    /// Returns `true` if every floating-point field is finite.
    pub fn is_finite(&self) -> bool {
        all_finite(&self.horizon_means())
            && all_finite(&[
                self.acs_divergence,
                self.gt_divergence,
                self.divergence_ratio,
                self.presence_accuracy,
            ])
            && all_opt_finite(&[self.acs_accuracy, self.mean_centroid_err_px])
            && all_opt_finite(&self.reward_done_opts())
    }
}

/// Complete multi-environment 4-axis world-model benchmark report.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorldBenchReport {
    /// Engine version ([`WORLD_BENCH_ENGINE_VERSION`]) that produced this report.
    pub engine_version: u32,
    /// Name of the evaluated entry.
    pub entry_name: String,
    /// Configuration under which the suite was executed.
    pub config: WorldBenchConfig,
    /// Per-environment benchmark reports in configured order.
    pub envs: Vec<WorldEnvReport>,
    /// Macro-averaged summary across all evaluated environments.
    pub summary: WorldBenchSummary,
}

impl WorldBenchReport {
    /// Creates a [`WorldBenchReport`] from validated inputs and enforces finite-float safety.
    pub(crate) fn new(
        entry_name: String,
        config: WorldBenchConfig,
        envs: Vec<WorldEnvReport>,
    ) -> Result<Self> {
        let summary = WorldBenchSummary::from_envs(&envs);
        let report = Self { engine_version: WORLD_BENCH_ENGINE_VERSION, entry_name, config, envs, summary };
        report.check_finite()?;
        Ok(report)
    }

    /// Returns `true` if every floating-point number in the report (including `config.policy`) is finite.
    pub fn is_finite(&self) -> bool {
        policy_is_finite(&self.config.policy)
            && self.envs.iter().all(WorldEnvReport::is_finite)
            && self.summary.is_finite()
    }

    /// Returns an error if any floating-point field in the report is `NaN` or infinite.
    pub fn check_finite(&self) -> Result<()> {
        if !self.is_finite() {
            return Err(WorldBenchError::Entry(
                "world benchmark report contains a non-finite floating-point value".into(),
            ));
        }
        Ok(())
    }

    /// Deterministic 128-bit lowercase hexadecimal fingerprint covering the suite engine version and config.
    ///
    /// Two entries evaluated under the same suite version and configuration share an identical
    /// `config_fingerprint()`.
    pub fn config_fingerprint(&self) -> String {
        let mut h = Digest128::new(0x574F_524C_4443_4647);
        h.write_u32(self.engine_version);
        hash_config(&mut h, &self.config);
        h.finish_hex()
    }

    /// Deterministic 128-bit lowercase hexadecimal fingerprint covering `engine_version`, `entry_name`,
    /// `config`, every per-environment metric, and `summary`.
    ///
    /// Bit-identical across Linux/Windows, debug/release builds, and rayon thread counts.
    pub fn fingerprint(&self) -> String {
        let mut h = Digest128::new(0x574F_524C_4452_5054);
        h.write_u32(self.engine_version);
        h.write_str(&self.entry_name);
        hash_config(&mut h, &self.config);
        h.write_u64(self.envs.len() as u64);
        for env in &self.envs {
            hash_env_report(&mut h, env);
        }
        hash_summary(&mut h, &self.summary);
        h.finish_hex()
    }
}

/// Deterministic two-lane 128-bit FNV-1a + SplitMix64 digest with zero external dependencies.
pub(crate) struct Digest128 {
    hi: u64,
    lo: u64,
}

impl Digest128 {
    pub(crate) fn new(domain: u64) -> Self {
        let mut d = Self { hi: 0xCBF2_9CE4_8422_2325 ^ domain, lo: 0xAF63_DC4C_8601_EC8C ^ !domain };
        d.write_u64(domain);
        d
    }

    fn write_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.lo = (self.lo ^ b as u64).wrapping_mul(0x0100_0000_01B3);
            self.hi = (self.hi ^ ((b as u64) << 1) ^ (self.lo >> 56)).wrapping_mul(0x0100_0000_01B3);
        }
    }

    fn write_opt<T>(&mut self, v: Option<T>, f: impl FnOnce(&mut Self, T)) {
        match v {
            Some(x) => {
                self.write_u8(1);
                f(self, x);
            }
            None => self.write_u8(0),
        }
    }

    pub(crate) fn write_u8(&mut self, v: u8) {
        self.write_bytes(&[v]);
    }
    pub(crate) fn write_u8s(&mut self, vs: &[u8]) {
        self.write_bytes(vs);
    }
    pub(crate) fn write_u32(&mut self, v: u32) {
        self.write_bytes(&v.to_le_bytes());
    }
    pub(crate) fn write_u32s(&mut self, vs: &[u32]) {
        vs.iter().for_each(|&v| self.write_u32(v));
    }
    pub(crate) fn write_u64(&mut self, v: u64) {
        self.write_bytes(&v.to_le_bytes());
    }
    pub(crate) fn write_u64s(&mut self, vs: &[u64]) {
        vs.iter().for_each(|&v| self.write_u64(v));
    }
    pub(crate) fn write_f32(&mut self, v: f32) {
        let canonical = if v == 0.0 { 0.0f32 } else { v };
        self.write_bytes(&canonical.to_bits().to_le_bytes());
    }
    pub(crate) fn write_f32s(&mut self, vs: &[f32]) {
        vs.iter().for_each(|&v| self.write_f32(v));
    }
    pub(crate) fn write_opt_f32(&mut self, v: Option<f32>) {
        self.write_opt(v, Self::write_f32);
    }
    pub(crate) fn write_f64(&mut self, v: f64) {
        self.write_bytes(&clean_f64(v).to_bits().to_le_bytes());
    }
    pub(crate) fn write_f64s(&mut self, vs: &[f64]) {
        vs.iter().for_each(|&v| self.write_f64(v));
    }
    pub(crate) fn write_opt_f64(&mut self, v: Option<f64>) {
        self.write_opt(v, Self::write_f64);
    }
    pub(crate) fn write_opt_f64_u32tag(&mut self, v: Option<f64>) {
        match v {
            Some(x) => {
                self.write_u32(1);
                self.write_f64(x);
            }
            None => self.write_u32(0),
        }
    }
    pub(crate) fn write_opt_f64s(&mut self, vs: &[Option<f64>]) {
        vs.iter().for_each(|&v| self.write_opt_f64(v));
    }
    pub(crate) fn write_str(&mut self, s: &str) {
        self.write_u64(s.len() as u64);
        self.write_bytes(s.as_bytes());
    }
    pub(crate) fn write_opt_str(&mut self, s: Option<&str>) {
        self.write_opt(s, Self::write_str);
    }
    pub(crate) fn write_strs<S: AsRef<str>>(&mut self, ss: &[S]) {
        self.write_list(ss, |h, s| h.write_str(s.as_ref()));
    }

    pub(crate) fn write_list<T>(&mut self, items: &[T], mut f: impl FnMut(&mut Self, &T)) {
        self.write_u64(items.len() as u64);
        for item in items {
            f(self, item);
        }
    }

    pub(crate) fn write_policy(&mut self, policy: &PolicyKind) {
        match policy {
            PolicyKind::Random { sticky_prob } => {
                self.write_u8(0);
                self.write_f32(*sticky_prob);
            }
            PolicyKind::Expert => self.write_u8(1),
            PolicyKind::Paired => self.write_u8(3),
            PolicyKind::Mixed { expert_prob, sticky_prob, edge_probe_prob } => {
                self.write_u8(2);
                self.write_f32(*expert_prob);
                self.write_f32(*sticky_prob);
                self.write_f32(*edge_probe_prob);
            }
        }
    }

    pub(crate) fn finish_hex(self) -> String {
        let hi = crate::pixels::fmix(self.hi ^ self.lo.rotate_left(17));
        let lo = crate::pixels::fmix(self.lo ^ hi.rotate_left(31));
        format!("{hi:016x}{lo:016x}")
    }
}

fn hash_config(h: &mut Digest128, cfg: &WorldBenchConfig) {
    h.write_strs(&cfg.envs);
    h.write_u32s(&[
        cfg.resolution[0],
        cfg.resolution[1],
        cfg.context_len,
        cfg.horizon,
        cfg.episodes_per_env,
        cfg.counterfactual_pairs,
        cfg.counterfactual_horizon,
    ]);
    h.write_u64(cfg.seed);
    h.write_policy(&cfg.policy);
    h.write_u8(cfg.entity_color_tol);
    h.write_u8(match cfg.continuous {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    });
}

fn hash_env_report(h: &mut Digest128, env: &WorldEnvReport) {
    h.write_str(&env.env);
    h.write_str(&env.entry_name);
    h.write_u32s(&[env.resolution[0], env.resolution[1], env.episodes]);
    for list in [&env.horizon.steps, &env.horizon.anchors] {
        h.write_list(list, |h, s| {
            h.write_u32(s.step);
            h.write_f64s(&s.as_f64s());
        });
    }
    h.write_f64s(&env.horizon.means());

    let cf = &env.counterfactual;
    h.write_u32s(&[cf.pairs, cf.eligible_pairs, cf.horizon]);
    h.write_opt_f64(cf.acs_accuracy);
    h.write_f64s(&[cf.acs_divergence, cf.gt_divergence, cf.divergence_ratio]);

    let et = &env.entity_tracking;
    h.write_opt_f64(et.mean_centroid_err_px);
    h.write_f64s(&[et.presence_precision, et.presence_recall, et.presence_accuracy]);
    h.write_u64s(&[et.tracked_samples, et.matched_samples]);

    h.write_opt(env.reward_done.as_ref(), |h, rd| {
        h.write_u64s(&[rd.reward_samples, rd.nonzero_reward_samples, rd.done_samples]);
        h.write_opt_f64s(&rd.as_opt_f64s());
    });
}

fn hash_summary(h: &mut Digest128, s: &WorldBenchSummary) {
    h.write_f64s(&s.horizon_means());
    h.write_opt_f64(s.acs_accuracy);
    h.write_f64s(&[s.acs_divergence, s.gt_divergence, s.divergence_ratio]);
    h.write_opt_f64(s.mean_centroid_err_px);
    h.write_f64(s.presence_accuracy);
    h.write_u64(s.tracked_samples);
    h.write_opt_f64s(&s.reward_done_opts());
}
