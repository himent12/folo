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
    /// Returns `true` if every floating-point field is finite.
    pub fn is_finite(&self) -> bool {
        self.psnr.is_finite()
            && self.ssim.is_finite()
            && self.l1.is_finite()
            && self.mse.is_finite()
            && self.motion_delta_l1.is_finite()
            && self.motion_delta_error.is_finite()
            && self.copy_last_psnr.is_finite()
            && self.copy_last_delta_psnr.is_finite()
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
    /// Builds [`HorizonMetrics`] from a non-empty list of per-step metrics in step order `1..=H`.
    pub(crate) fn from_steps(steps: Vec<HorizonStepMetrics>) -> Self {
        let n = steps.len().max(1) as f64;
        let anchors = steps.iter().filter(|s| HORIZON_ANCHORS.contains(&s.step)).cloned().collect();
        let (mut psnr, mut ssim, mut l1, mut mse) = (0.0, 0.0, 0.0, 0.0);
        let (mut m_l1, mut m_err, mut cl_psnr, mut cl_delta) = (0.0, 0.0, 0.0, 0.0);
        for s in &steps {
            psnr += s.psnr;
            ssim += s.ssim;
            l1 += s.l1;
            mse += s.mse;
            m_l1 += s.motion_delta_l1;
            m_err += s.motion_delta_error;
            cl_psnr += s.copy_last_psnr;
            cl_delta += s.copy_last_delta_psnr;
        }
        Self {
            steps,
            anchors,
            mean_psnr: clean_f64(psnr / n),
            mean_ssim: clean_f64(ssim / n),
            mean_l1: clean_f64(l1 / n),
            mean_mse: clean_f64(mse / n),
            mean_motion_delta_l1: clean_f64(m_l1 / n),
            mean_motion_delta_error: clean_f64(m_err / n),
            mean_copy_last_psnr: clean_f64(cl_psnr / n),
            mean_copy_last_delta_psnr: clean_f64(cl_delta / n),
        }
    }

    /// Returns `true` if every floating-point field is finite.
    pub fn is_finite(&self) -> bool {
        self.steps.iter().all(HorizonStepMetrics::is_finite)
            && self.anchors.iter().all(HorizonStepMetrics::is_finite)
            && self.mean_psnr.is_finite()
            && self.mean_ssim.is_finite()
            && self.mean_l1.is_finite()
            && self.mean_mse.is_finite()
            && self.mean_motion_delta_l1.is_finite()
            && self.mean_motion_delta_error.is_finite()
            && self.mean_copy_last_psnr.is_finite()
            && self.mean_copy_last_delta_psnr.is_finite()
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
            && self.acs_divergence.is_finite()
            && self.gt_divergence.is_finite()
            && self.divergence_ratio.is_finite()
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
            && self.presence_precision.is_finite()
            && self.presence_recall.is_finite()
            && self.presence_accuracy.is_finite()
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
    /// Returns `true` if every present floating-point field is finite.
    pub fn is_finite(&self) -> bool {
        [
            self.reward_mae,
            self.reward_rmse,
            self.nonzero_reward_sign_acc,
            self.done_precision,
            self.done_recall,
            self.done_f1,
        ]
        .into_iter()
        .flatten()
        .all(f64::is_finite)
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
        let n = envs.len().max(1) as f64;
        let avg = |f: fn(&WorldEnvReport) -> f64| clean_f64(envs.iter().map(f).sum::<f64>() / n);
        let avg_env_opt = |f: fn(&WorldEnvReport) -> Option<f64>| -> Option<f64> {
            let mut sum = 0.0;
            let mut count = 0u64;
            for r in envs {
                if let Some(v) = f(r) {
                    sum += v;
                    count += 1;
                }
            }
            (count > 0).then(|| clean_f64(sum / count as f64))
        };
        let avg_rd_opt = |f: fn(&RewardDoneMetrics) -> Option<f64>| -> Option<f64> {
            let mut sum = 0.0;
            let mut count = 0u64;
            for r in envs {
                if let Some(rd) = &r.reward_done
                    && let Some(v) = f(rd)
                {
                    sum += v;
                    count += 1;
                }
            }
            (count > 0).then(|| clean_f64(sum / count as f64))
        };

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
            acs_accuracy: avg_env_opt(|e| e.counterfactual.acs_accuracy),
            acs_divergence,
            gt_divergence,
            divergence_ratio,
            mean_centroid_err_px: avg_env_opt(|e| e.entity_tracking.mean_centroid_err_px),
            presence_accuracy: avg(|e| e.entity_tracking.presence_accuracy),
            tracked_samples: envs.iter().map(|e| e.entity_tracking.tracked_samples).sum(),
            reward_mae: avg_rd_opt(|rd| rd.reward_mae),
            reward_rmse: avg_rd_opt(|rd| rd.reward_rmse),
            nonzero_reward_sign_acc: avg_rd_opt(|rd| rd.nonzero_reward_sign_acc),
            done_precision: avg_rd_opt(|rd| rd.done_precision),
            done_recall: avg_rd_opt(|rd| rd.done_recall),
            done_f1: avg_rd_opt(|rd| rd.done_f1),
        }
    }

    /// Returns `true` if every floating-point field is finite.
    pub fn is_finite(&self) -> bool {
        self.mean_psnr.is_finite()
            && self.mean_ssim.is_finite()
            && self.mean_l1.is_finite()
            && self.mean_mse.is_finite()
            && self.mean_motion_delta_l1.is_finite()
            && self.mean_motion_delta_error.is_finite()
            && self.mean_copy_last_psnr.is_finite()
            && self.mean_copy_last_delta_psnr.is_finite()
            && self.acs_accuracy.is_none_or(f64::is_finite)
            && self.acs_divergence.is_finite()
            && self.gt_divergence.is_finite()
            && self.divergence_ratio.is_finite()
            && self.mean_centroid_err_px.is_none_or(f64::is_finite)
            && self.presence_accuracy.is_finite()
            && [
                self.reward_mae,
                self.reward_rmse,
                self.nonzero_reward_sign_acc,
                self.done_precision,
                self.done_recall,
                self.done_f1,
            ]
            .into_iter()
            .flatten()
            .all(f64::is_finite)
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
struct Digest128 {
    hi: u64,
    lo: u64,
}

impl Digest128 {
    fn new(domain: u64) -> Self {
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

    fn write_u8(&mut self, v: u8) {
        self.write_bytes(&[v]);
    }

    fn write_u32(&mut self, v: u32) {
        self.write_bytes(&v.to_le_bytes());
    }

    fn write_u64(&mut self, v: u64) {
        self.write_bytes(&v.to_le_bytes());
    }

    fn write_f32(&mut self, v: f32) {
        let canonical = if v == 0.0 { 0.0f32 } else { v };
        self.write_bytes(&canonical.to_bits().to_le_bytes());
    }

    fn write_f64(&mut self, v: f64) {
        let canonical = clean_f64(v);
        self.write_bytes(&canonical.to_bits().to_le_bytes());
    }

    fn write_opt_f64(&mut self, v: Option<f64>) {
        match v {
            Some(x) => {
                self.write_u8(1);
                self.write_f64(x);
            }
            None => self.write_u8(0),
        }
    }

    fn write_str(&mut self, s: &str) {
        self.write_u64(s.len() as u64);
        self.write_bytes(s.as_bytes());
    }

    fn finish_hex(self) -> String {
        let hi = mix64(self.hi ^ self.lo.rotate_left(17));
        let lo = mix64(self.lo ^ hi.rotate_left(31));
        format!("{hi:016x}{lo:016x}")
    }
}

#[inline]
fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn hash_config(h: &mut Digest128, cfg: &WorldBenchConfig) {
    h.write_u64(cfg.envs.len() as u64);
    for env in &cfg.envs {
        h.write_str(env);
    }
    h.write_u32(cfg.resolution[0]);
    h.write_u32(cfg.resolution[1]);
    h.write_u32(cfg.context_len);
    h.write_u32(cfg.horizon);
    h.write_u32(cfg.episodes_per_env);
    h.write_u32(cfg.counterfactual_pairs);
    h.write_u32(cfg.counterfactual_horizon);
    h.write_u64(cfg.seed);
    match &cfg.policy {
        PolicyKind::Random { sticky_prob } => {
            h.write_u8(0);
            h.write_f32(*sticky_prob);
        }
        PolicyKind::Expert => h.write_u8(1),
        PolicyKind::Mixed { expert_prob, sticky_prob, edge_probe_prob } => {
            h.write_u8(2);
            h.write_f32(*expert_prob);
            h.write_f32(*sticky_prob);
            h.write_f32(*edge_probe_prob);
        }
    }
    h.write_u8(cfg.entity_color_tol);
    match cfg.continuous {
        None => h.write_u8(0),
        Some(false) => h.write_u8(1),
        Some(true) => h.write_u8(2),
    }
}

fn hash_step(h: &mut Digest128, s: &HorizonStepMetrics) {
    h.write_u32(s.step);
    h.write_f64(s.psnr);
    h.write_f64(s.ssim);
    h.write_f64(s.l1);
    h.write_f64(s.mse);
    h.write_f64(s.motion_delta_l1);
    h.write_f64(s.motion_delta_error);
    h.write_f64(s.copy_last_psnr);
    h.write_f64(s.copy_last_delta_psnr);
}

fn hash_env_report(h: &mut Digest128, env: &WorldEnvReport) {
    h.write_str(&env.env);
    h.write_str(&env.entry_name);
    h.write_u32(env.resolution[0]);
    h.write_u32(env.resolution[1]);
    h.write_u32(env.episodes);
    h.write_u64(env.horizon.steps.len() as u64);
    for s in &env.horizon.steps {
        hash_step(h, s);
    }
    h.write_u64(env.horizon.anchors.len() as u64);
    for a in &env.horizon.anchors {
        hash_step(h, a);
    }
    h.write_f64(env.horizon.mean_psnr);
    h.write_f64(env.horizon.mean_ssim);
    h.write_f64(env.horizon.mean_l1);
    h.write_f64(env.horizon.mean_mse);
    h.write_f64(env.horizon.mean_motion_delta_l1);
    h.write_f64(env.horizon.mean_motion_delta_error);
    h.write_f64(env.horizon.mean_copy_last_psnr);
    h.write_f64(env.horizon.mean_copy_last_delta_psnr);

    h.write_u32(env.counterfactual.pairs);
    h.write_u32(env.counterfactual.eligible_pairs);
    h.write_u32(env.counterfactual.horizon);
    h.write_opt_f64(env.counterfactual.acs_accuracy);
    h.write_f64(env.counterfactual.acs_divergence);
    h.write_f64(env.counterfactual.gt_divergence);
    h.write_f64(env.counterfactual.divergence_ratio);

    h.write_opt_f64(env.entity_tracking.mean_centroid_err_px);
    h.write_f64(env.entity_tracking.presence_precision);
    h.write_f64(env.entity_tracking.presence_recall);
    h.write_f64(env.entity_tracking.presence_accuracy);
    h.write_u64(env.entity_tracking.tracked_samples);
    h.write_u64(env.entity_tracking.matched_samples);

    match &env.reward_done {
        None => h.write_u8(0),
        Some(rd) => {
            h.write_u8(1);
            h.write_u64(rd.reward_samples);
            h.write_u64(rd.nonzero_reward_samples);
            h.write_u64(rd.done_samples);
            h.write_opt_f64(rd.reward_mae);
            h.write_opt_f64(rd.reward_rmse);
            h.write_opt_f64(rd.nonzero_reward_sign_acc);
            h.write_opt_f64(rd.done_precision);
            h.write_opt_f64(rd.done_recall);
            h.write_opt_f64(rd.done_f1);
        }
    }
}

fn hash_summary(h: &mut Digest128, s: &WorldBenchSummary) {
    h.write_f64(s.mean_psnr);
    h.write_f64(s.mean_ssim);
    h.write_f64(s.mean_l1);
    h.write_f64(s.mean_mse);
    h.write_f64(s.mean_motion_delta_l1);
    h.write_f64(s.mean_motion_delta_error);
    h.write_f64(s.mean_copy_last_psnr);
    h.write_f64(s.mean_copy_last_delta_psnr);
    h.write_opt_f64(s.acs_accuracy);
    h.write_f64(s.acs_divergence);
    h.write_f64(s.gt_divergence);
    h.write_f64(s.divergence_ratio);
    h.write_opt_f64(s.mean_centroid_err_px);
    h.write_f64(s.presence_accuracy);
    h.write_u64(s.tracked_samples);
    h.write_opt_f64(s.reward_mae);
    h.write_opt_f64(s.reward_rmse);
    h.write_opt_f64(s.nonzero_reward_sign_acc);
    h.write_opt_f64(s.done_precision);
    h.write_opt_f64(s.done_recall);
    h.write_opt_f64(s.done_f1);
}
