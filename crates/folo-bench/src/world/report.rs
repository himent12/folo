//! Report types, summary aggregation, finite-float validation, and canonical fingerprinting for the
//! 4-axis world-model benchmark suite.

use folo_data::world::PolicyKind;

use super::config::{WorldBenchConfig, policy_is_finite};
use super::{Result, WORLD_BENCH_ENGINE_VERSION, WorldBenchError};
use crate::{bench_structs, short_fns};

/// Standard horizon step anchors surfaced in [`HorizonMetrics::anchors`] (for all anchors `<= horizon`).
pub const HORIZON_ANCHORS: [u32; 5] = [1, 4, 8, 16, 32];

short_fns! {
    #[inline] pub(crate) fn clean_f64(v: f64) -> f64 => if v == 0.0 { 0.0 } else { v } => "Normalizes `-0.0` to `+0.0` so JSON formatting and bit-level fingerprints are canonical.";
    #[inline] pub(crate) fn all_finite(xs: &[f64]) -> bool => xs.iter().all(|v| v.is_finite()) => "Returns `true` iff every element in `xs` is finite (NaN-safe).";
    #[inline] pub(crate) fn all_opt_finite(xs: &[Option<f64>]) -> bool => xs.iter().flatten().all(|v| v.is_finite()) => "Returns `true` iff every `Some` element in `xs` is finite (NaN-safe).";
    #[inline] pub(crate) fn mean_f64<T>(xs: &[T], f: impl Fn(&T) -> f64) -> f64 => if xs.is_empty() { 0.0 } else { clean_f64(xs.iter().map(f).sum::<f64>() / xs.len() as f64) } => "Canonical macro-mean across `xs` (returns `0.0` when `xs` is empty).";
    #[inline] pub(crate) fn mean_opt_f64<T>(xs: &[T], f: impl Fn(&T) -> Option<f64>) -> Option<f64> => { let (sum, count) = xs.iter().filter_map(f).fold((0.0, 0u64), |(s, c), v| (s + v, c + 1)); (count > 0).then(|| clean_f64(sum / count as f64)) } => "Canonical macro-mean across `Some` values produced by `f` over `xs`.";
}

/// Checks that all `f64` values (and optional `Option<f64>` values after `;`) are finite.
macro_rules! is_finite_all {
    ($($f:expr),* $(,)?) => { $crate::world::report::all_finite(&[$($f),*]) };
    ($($f:expr),* ; $($o:expr),* $(,)?) => {
        $crate::world::report::all_finite(&[$($f),*]) && $crate::world::report::all_opt_finite(&[$($o),*])
    };
}
pub(crate) use is_finite_all;

bench_structs! {
    /// Metrics at a single autoregressive rollout step `h` (`1..=H`) averaged across episodes.
    HorizonStepMetrics {
        pub step: u32 => "1-based rollout step index (`h = 1..=H`).",
        pub psnr: f64 => "Mean PSNR (dB) between predicted and ground-truth frame, capped at [`super::MAX_PSNR_DB`].",
        pub ssim: f64 => "Mean windowed 7×7 SSIM between predicted and ground-truth frame (`1.0` for exact match).",
        pub l1: f64 => "Mean pixel L1 error in `[0.0, 1.0]`.", pub mse: f64 => "Mean pixel MSE in `[0.0, 1.0]`.",
        pub motion_delta_l1: f64 => "Mean temporal pixel L1 delta between consecutive predicted frames (`pred[h-1] -> pred[h]`).",
        pub motion_delta_error: f64 => "Mean absolute error between predicted temporal delta and ground-truth temporal delta.",
        pub copy_last_psnr: f64 => "Mean finite PSNR (dB) of the copy-last-context-frame baseline against ground truth at step `h`.",
        pub copy_last_delta_psnr: f64 => "Mean PSNR gain over copying the last context frame (`psnr - copy_last_psnr`).",
    }
    /// Axis 1 — Horizon Decay & Motion Fidelity across steps `1..=H`.
    HorizonMetrics {
        pub steps: Vec<HorizonStepMetrics> => "Per-step metrics for every rollout step `h = 1..=H`.",
        pub anchors: Vec<HorizonStepMetrics> => "Summary anchor steps (`h` in `[1, 4, 8, 16, 32]` with `h <= H`).",
        pub mean_psnr: f64 => "Mean PSNR (dB) across all horizon steps `1..=H`.", pub mean_ssim: f64 => "Mean SSIM across all horizon steps `1..=H`.",
        pub mean_l1: f64 => "Mean pixel L1 error across all horizon steps `1..=H`.", pub mean_mse: f64 => "Mean pixel MSE across all horizon steps `1..=H`.",
        pub mean_motion_delta_l1: f64 => "Mean predicted temporal delta L1 across all horizon steps `1..=H`.",
        pub mean_motion_delta_error: f64 => "Mean temporal delta error against ground truth across all horizon steps `1..=H`.",
        pub mean_copy_last_psnr: f64 => "Mean copy-last baseline PSNR (dB) across all horizon steps `1..=H`.",
        pub mean_copy_last_delta_psnr: f64 => "Mean PSNR gain over copy-last (`mean_psnr - mean_copy_last_psnr`) across all horizon steps `1..=H`.",
    }
    /// Axis 2 — Counterfactual Action Sensitivity (ACS).
    CounterfactualMetrics {
        pub pairs: u32 => "Total number of paired counterfactual branches configured and evaluated.",
        pub eligible_pairs: u32 => "Number of pairs whose ground-truth branches diverged (`gt_div > 0.0`) and were eligible for ACS accuracy.",
        pub horizon: u32 => "Rollout length in steps per branch.",
        @opt pub acs_accuracy: Option<f64> => "Fraction of eligible pairs where `L1(pred_1, gt_1) + L1(pred_2, gt_2) < L1(pred_1, gt_2) + L1(pred_2, gt_1)`. Absent (`None`) when `eligible_pairs == 0`.",
        pub acs_divergence: f64 => "Mean pixel L1 divergence between the entry's paired rollouts (`pred_1` vs `pred_2`).",
        pub gt_divergence: f64 => "Mean pixel L1 divergence between the ground-truth paired rollouts (`gt_1` vs `gt_2`).",
        pub divergence_ratio: f64 => "Ratio `acs_divergence / gt_divergence` (`0.0` when `gt_divergence == 0.0`).",
    }
    /// Axis 3 — Entity Tracking & Object Permanence.
    EntityTrackingMetrics {
        @opt pub mean_centroid_err_px: Option<f64> => "Mean Euclidean centroid error in pixels across entity observations visible in both GT and prediction. Absent (`None`) when `matched_samples == 0` so collapsed blank predictions never score `0.0` px.",
        pub presence_precision: f64 => "Precision of predicted entity presence (`TP / (TP + FP)`).",
        pub presence_recall: f64 => "Recall of predicted entity presence (`TP / (TP + FN)`).",
        pub presence_accuracy: f64 => "F1 score of object presence vs vanishing/hallucinating (`2 * TP / (2 * TP + FP + FN)`).",
        pub tracked_samples: u64 => "Number of active/visible entity-step observations evaluated (`TP + FN`).",
        pub matched_samples: u64 => "Number of entity-step observations matched in both GT and prediction (`TP`).",
    }
    /// Axis 4 — Reward & Done Calibration (populated when the entry emits rewards and/or done flags).
    RewardDoneMetrics {
        pub reward_samples: u64 => "Number of rollout steps on which the entry emitted a reward prediction.",
        pub nonzero_reward_samples: u64 => "Number of reward-predicted steps whose ground-truth reward was non-zero.",
        pub done_samples: u64 => "Number of rollout steps on which the entry emitted a done prediction.",
        @opt pub reward_mae: Option<f64> => "Mean absolute reward error.", @opt pub reward_rmse: Option<f64> => "Root mean squared reward error.",
        @opt pub nonzero_reward_sign_acc: Option<f64> => "Sign agreement accuracy on steps with non-zero ground-truth reward.",
        @opt pub done_precision: Option<f64> => "Precision of natural terminal (`DoneFlag::Terminated`) predictions.",
        @opt pub done_recall: Option<f64> => "Recall of natural terminal (`DoneFlag::Terminated`) predictions.",
        @opt pub done_f1: Option<f64> => "F1 score of natural terminal (`DoneFlag::Terminated`) predictions.",
    }
    /// Complete 4-axis benchmark report for one environment (`arena`, `breakout`, or `drive`).
    WorldEnvReport {
        pub env: String => "Canonical environment name (`\"arena\"`, `\"breakout\"`, or `\"drive\"`).", pub entry_name: String => "Name of the evaluated entry.",
        pub resolution: [u32; 2] => "Frame `[width, height]` in pixels.", pub episodes: u32 => "Number of episodes evaluated.",
        pub horizon: HorizonMetrics => "Axis 1 — horizon decay and motion fidelity.", pub counterfactual: CounterfactualMetrics => "Axis 2 — counterfactual action sensitivity.",
        pub entity_tracking: EntityTrackingMetrics => "Axis 3 — colour-signature entity tracking and object permanence.",
        @opt pub reward_done: Option<RewardDoneMetrics> => "Axis 4 — reward and done calibration (absent when entry emits neither rewards nor dones).",
    }
    /// Aggregate summary across all environments evaluated in a [`WorldBenchReport`].
    WorldBenchSummary {
        pub mean_psnr: f64 => "Macro-average horizon mean PSNR (dB) across environments.", pub mean_ssim: f64 => "Macro-average horizon mean SSIM across environments.",
        pub mean_l1: f64 => "Macro-average horizon mean L1 error across environments.", pub mean_mse: f64 => "Macro-average horizon mean MSE across environments.",
        pub mean_motion_delta_l1: f64 => "Macro-average predicted temporal delta L1 across environments.", pub mean_motion_delta_error: f64 => "Macro-average temporal delta error across environments.",
        pub mean_copy_last_psnr: f64 => "Macro-average copy-last baseline PSNR (dB) across environments.", pub mean_copy_last_delta_psnr: f64 => "Macro-average PSNR gain over copy-last across environments.",
        @opt pub acs_accuracy: Option<f64> => "Macro-average counterfactual action-sensitivity accuracy across environments with eligible pairs.",
        pub acs_divergence: f64 => "Macro-average counterfactual rollout divergence across environments.", pub gt_divergence: f64 => "Macro-average ground-truth counterfactual divergence across environments.",
        pub divergence_ratio: f64 => "Aggregate ratio `acs_divergence / gt_divergence` (`0.0` when `gt_divergence == 0.0`).",
        @opt pub mean_centroid_err_px: Option<f64> => "Macro-average entity centroid error (pixels) across environments with at least one matched entity.",
        pub presence_accuracy: f64 => "Macro-average entity presence F1 across environments.", pub tracked_samples: u64 => "Total active entity-step observations evaluated across all environments.",
        @opt pub reward_mae: Option<f64> => "Macro-average reward MAE across environments reporting rewards.", @opt pub reward_rmse: Option<f64> => "Macro-average reward RMSE across environments reporting rewards.",
        @opt pub nonzero_reward_sign_acc: Option<f64> => "Macro-average non-zero reward sign accuracy across environments with non-zero ground-truth rewards.",
        @opt pub done_precision: Option<f64> => "Macro-average natural terminal (`DoneFlag::Terminated`) precision across environments reporting done flags.",
        @opt pub done_recall: Option<f64> => "Macro-average natural terminal (`DoneFlag::Terminated`) recall across environments reporting done flags.",
        @opt pub done_f1: Option<f64> => "Macro-average natural terminal (`DoneFlag::Terminated`) F1 across environments reporting done flags.",
    }
    /// Complete multi-environment 4-axis world-model benchmark report.
    WorldBenchReport {
        pub engine_version: u32 => "Engine version ([`WORLD_BENCH_ENGINE_VERSION`]) that produced this report.",
        pub entry_name: String => "Name of the evaluated entry.", pub config: WorldBenchConfig => "Configuration under which the suite was executed.",
        pub envs: Vec<WorldEnvReport> => "Per-environment benchmark reports in configured order.", pub summary: WorldBenchSummary => "Macro-averaged summary across all evaluated environments.",
    }
}

macro_rules! impl_field_arrays {
    ($($ty:ident { $(fn $name:ident(&self) -> [$et:ty; $n:literal] = [$($f:ident),+];)+ })*) => {$(
        impl $ty { $(fn $name(&self) -> [$et; $n] { [$(self.$f),+] })+ }
    )*};
}
impl_field_arrays! {
    HorizonStepMetrics { fn as_f64s(&self) -> [f64; 8] = [psnr, ssim, l1, mse, motion_delta_l1, motion_delta_error, copy_last_psnr, copy_last_delta_psnr]; }
    HorizonMetrics { fn means(&self) -> [f64; 8] = [mean_psnr, mean_ssim, mean_l1, mean_mse, mean_motion_delta_l1, mean_motion_delta_error, mean_copy_last_psnr, mean_copy_last_delta_psnr]; }
    RewardDoneMetrics { fn as_opt_f64s(&self) -> [Option<f64>; 6] = [reward_mae, reward_rmse, nonzero_reward_sign_acc, done_precision, done_recall, done_f1]; }
    WorldBenchSummary {
        fn horizon_means(&self) -> [f64; 8] = [mean_psnr, mean_ssim, mean_l1, mean_mse, mean_motion_delta_l1, mean_motion_delta_error, mean_copy_last_psnr, mean_copy_last_delta_psnr];
        fn reward_done_opts(&self) -> [Option<f64>; 6] = [reward_mae, reward_rmse, nonzero_reward_sign_acc, done_precision, done_recall, done_f1];
    }
}

macro_rules! impl_is_finite {
    ($($ty:ident => $doc:literal, |$s:ident| $body:expr;)*) => {$(
        impl $ty { #[doc = $doc] pub fn is_finite(&$s) -> bool { $body } }
    )*};
}
impl_is_finite! {
    HorizonStepMetrics => "Returns `true` if every floating-point field is finite.", |self| all_finite(&self.as_f64s());
    HorizonMetrics => "Returns `true` if every floating-point field is finite.", |self| self.steps.iter().all(HorizonStepMetrics::is_finite) && self.anchors.iter().all(HorizonStepMetrics::is_finite) && all_finite(&self.means());
    CounterfactualMetrics => "Returns `true` if every floating-point field is finite.", |self| self.acs_accuracy.is_none_or(f64::is_finite) && all_finite(&[self.acs_divergence, self.gt_divergence, self.divergence_ratio]);
    EntityTrackingMetrics => "Returns `true` if every floating-point field is finite.", |self| self.mean_centroid_err_px.is_none_or(f64::is_finite) && all_finite(&[self.presence_precision, self.presence_recall, self.presence_accuracy]);
    RewardDoneMetrics => "Returns `true` if every present floating-point field is finite.", |self| all_opt_finite(&self.as_opt_f64s());
    WorldEnvReport => "Returns `true` if every floating-point field in this environment report is finite.", |self| self.horizon.is_finite() && self.counterfactual.is_finite() && self.entity_tracking.is_finite() && self.reward_done.as_ref().is_none_or(RewardDoneMetrics::is_finite);
    WorldBenchSummary => "Returns `true` if every floating-point field is finite.", |self| all_finite(&self.horizon_means()) && all_finite(&[self.acs_divergence, self.gt_divergence, self.divergence_ratio, self.presence_accuracy]) && all_opt_finite(&[self.acs_accuracy, self.mean_centroid_err_px]) && all_opt_finite(&self.reward_done_opts());
}

macro_rules! unpack_struct {
    ($ty:ident, $arr:expr => [$($f:ident),+], { $($rest:tt)* }) => {{
        let [$($f),+] = $arr;
        $ty { $($f,)+ $($rest)* }
    }};
}

impl HorizonStepMetrics {
    pub(crate) fn from_values(step: u32, v: [f64; 8]) -> Self {
        unpack_struct!(Self, v.map(clean_f64) => [psnr, ssim, l1, mse, motion_delta_l1, motion_delta_error, copy_last_psnr, copy_last_delta_psnr], { step })
    }
}

impl HorizonMetrics {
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
        unpack_struct!(Self, sums.map(|v| clean_f64(v / n)) => [mean_psnr, mean_ssim, mean_l1, mean_mse, mean_motion_delta_l1, mean_motion_delta_error, mean_copy_last_psnr, mean_copy_last_delta_psnr], { steps, anchors })
    }
}

impl WorldBenchSummary {
    /// Computes the macro-average summary from per-environment reports.
    pub(crate) fn from_envs(envs: &[WorldEnvReport]) -> Self {
        let hm = std::array::from_fn(|i| mean_f64(envs, |e| e.horizon.means()[i]));
        let rd = std::array::from_fn(|i| {
            mean_opt_f64(envs, |e| e.reward_done.as_ref().and_then(|r| r.as_opt_f64s()[i]))
        });
        let (acs_divergence, gt_divergence) = (
            mean_f64(envs, |e| e.counterfactual.acs_divergence),
            mean_f64(envs, |e| e.counterfactual.gt_divergence),
        );
        let [reward_mae, reward_rmse, nonzero_reward_sign_acc, done_precision, done_recall, done_f1] = rd;
        unpack_struct!(Self, hm => [mean_psnr, mean_ssim, mean_l1, mean_mse, mean_motion_delta_l1, mean_motion_delta_error, mean_copy_last_psnr, mean_copy_last_delta_psnr], {
            acs_accuracy: mean_opt_f64(envs, |e| e.counterfactual.acs_accuracy),
            acs_divergence, gt_divergence,
            divergence_ratio: if gt_divergence > 0.0 { clean_f64(acs_divergence / gt_divergence) } else { 0.0 },
            mean_centroid_err_px: mean_opt_f64(envs, |e| e.entity_tracking.mean_centroid_err_px),
            presence_accuracy: mean_f64(envs, |e| e.entity_tracking.presence_accuracy),
            tracked_samples: envs.iter().map(|e| e.entity_tracking.tracked_samples).sum(),
            reward_mae, reward_rmse, nonzero_reward_sign_acc, done_precision, done_recall, done_f1,
        })
    }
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
        crate::ensure!(
            self.is_finite(),
            WorldBenchError::Entry(
                "world benchmark report contains a non-finite floating-point value".into()
            ),
        );
        Ok(())
    }

    /// Deterministic 128-bit lowercase hexadecimal fingerprint covering the suite engine version and config.
    ///
    /// Two entries evaluated under the same suite version and configuration share an identical
    /// `config_fingerprint()`.
    pub fn config_fingerprint(&self) -> String {
        let mut h = Digest128::new(0x574F_524C_4443_4647);
        digest_write!(h; u32: self.engine_version, call: hash_config(&self.config));
        h.finish_hex()
    }

    /// Deterministic 128-bit lowercase hexadecimal fingerprint covering `engine_version`, `entry_name`,
    /// `config`, every per-environment metric, and `summary`.
    ///
    /// Bit-identical across Linux/Windows, debug/release builds, and rayon thread counts.
    pub fn fingerprint(&self) -> String {
        let mut h = Digest128::new(0x574F_524C_4452_5054);
        digest_write!(h;
            u32: self.engine_version, str: &self.entry_name, call: hash_config(&self.config),
            list: &self.envs => hash_env_report, call: hash_summary(&self.summary)
        );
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

    short_fns! {
        pub(crate) fn write_opt<T>(&mut self, v: Option<T>, f: impl FnOnce(&mut Self, T)) => { self.write_u8(u8::from(v.is_some())); if let Some(x) = v { f(self, x); } } => "Writes a presence tag followed by the inner value when `Some`.";
        pub(crate) fn write_u8(&mut self, v: u8) => self.write_bytes(&[v]) => "Writes one byte.";
        pub(crate) fn write_u8s(&mut self, vs: &[u8]) => self.write_bytes(vs) => "Writes raw bytes.";
        pub(crate) fn write_u32(&mut self, v: u32) => self.write_bytes(&v.to_le_bytes()) => "Writes a little-endian `u32`.";
        pub(crate) fn write_u64(&mut self, v: u64) => self.write_bytes(&v.to_le_bytes()) => "Writes a little-endian `u64`.";
        pub(crate) fn write_f32(&mut self, v: f32) => self.write_bytes(&(if v == 0.0 { 0.0f32 } else { v }).to_bits().to_le_bytes()) => "Writes a canonicalised `f32`.";
        pub(crate) fn write_f64(&mut self, v: f64) => self.write_bytes(&clean_f64(v).to_bits().to_le_bytes()) => "Writes a canonicalised `f64`.";
        pub(crate) fn write_str(&mut self, s: &str) => { self.write_u64(s.len() as u64); self.write_bytes(s.as_bytes()); } => "Writes a length-prefixed UTF-8 string.";
        pub(crate) fn write_opt_f64_u32tag(&mut self, v: Option<f64>) => { self.write_u32(u32::from(v.is_some())); if let Some(x) = v { self.write_f64(x); } } => "Writes an `Option<f64>` with a `u32` presence tag.";
        pub(crate) fn write_list<T>(&mut self, items: &[T], mut f: impl FnMut(&mut Self, &T)) => { self.write_u64(items.len() as u64); items.iter().for_each(|i| f(self, i)); } => "Writes a length-prefixed slice.";
        pub(crate) fn write_strs<S: AsRef<str>>(&mut self, ss: &[S]) => self.write_list(ss, |h, s| h.write_str(s.as_ref())) => "Writes a length-prefixed slice of strings.";
        pub(crate) fn finish_hex(self) -> String => { let hi = crate::pixels::fmix(self.hi ^ self.lo.rotate_left(17)); let lo = crate::pixels::fmix(self.lo ^ hi.rotate_left(31)); format!("{hi:016x}{lo:016x}") } => "Finalises the digest as 32 lowercase hex characters.";
    }
    pub(crate) fn write_policy(&mut self, policy: &PolicyKind) {
        match *policy {
            PolicyKind::Random { sticky_prob } => {
                self.write_u8(0);
                self.write_f32(sticky_prob);
            }
            PolicyKind::Expert => self.write_u8(1),
            PolicyKind::Paired => self.write_u8(3),
            PolicyKind::Mixed { expert_prob, sticky_prob, edge_probe_prob } => {
                self.write_u8(2);
                self.write_f32s(&[expert_prob, sticky_prob, edge_probe_prob]);
            }
        }
    }
}

macro_rules! digest_fwd {
    (slice: $($fn:ident($ty:ty) => $one:ident),* ; opt: $($ofn:ident($oty:ty) => $oone:ident),*) => {
        impl Digest128 {
            $(pub(crate) fn $fn(&mut self, vs: &[$ty]) { vs.iter().for_each(|&v| self.$one(v)); })*
            $(pub(crate) fn $ofn(&mut self, v: Option<$oty>) { self.write_opt(v, Self::$oone); })*
        }
    };
}
digest_fwd!(
    slice: write_u32s(u32) => write_u32, write_u64s(u64) => write_u64,
           write_f32s(f32) => write_f32, write_f64s(f64) => write_f64,
           write_opt_f64s(Option<f64>) => write_opt_f64;
    opt: write_opt_f32(f32) => write_f32, write_opt_f64(f64) => write_f64,
         write_opt_str(&str) => write_str
);

macro_rules! digest_write {
    ($h:expr;) => {};
    ($h:expr; u8: $e:expr $(, $($r:tt)*)?) => { $h.write_u8($e); digest_write!($h; $($($r)*)?); };
    ($h:expr; u8s: $e:expr $(, $($r:tt)*)?) => { $h.write_u8s($e); digest_write!($h; $($($r)*)?); };
    ($h:expr; u32: $e:expr $(, $($r:tt)*)?) => { $h.write_u32($e); digest_write!($h; $($($r)*)?); };
    ($h:expr; u32s: $e:expr $(, $($r:tt)*)?) => { $h.write_u32s($e); digest_write!($h; $($($r)*)?); };
    ($h:expr; u64: $e:expr $(, $($r:tt)*)?) => { $h.write_u64($e); digest_write!($h; $($($r)*)?); };
    ($h:expr; u64s: $e:expr $(, $($r:tt)*)?) => { $h.write_u64s($e); digest_write!($h; $($($r)*)?); };
    ($h:expr; f32: $e:expr $(, $($r:tt)*)?) => { $h.write_f32($e); digest_write!($h; $($($r)*)?); };
    ($h:expr; f32s: $e:expr $(, $($r:tt)*)?) => { $h.write_f32s($e); digest_write!($h; $($($r)*)?); };
    ($h:expr; f64: $e:expr $(, $($r:tt)*)?) => { $h.write_f64($e); digest_write!($h; $($($r)*)?); };
    ($h:expr; f64s: $e:expr $(, $($r:tt)*)?) => { $h.write_f64s($e); digest_write!($h; $($($r)*)?); };
    ($h:expr; opt_f32: $e:expr $(, $($r:tt)*)?) => { $h.write_opt_f32($e); digest_write!($h; $($($r)*)?); };
    ($h:expr; opt_f64: $e:expr $(, $($r:tt)*)?) => { $h.write_opt_f64($e); digest_write!($h; $($($r)*)?); };
    ($h:expr; opt_f64s: $e:expr $(, $($r:tt)*)?) => { $h.write_opt_f64s($e); digest_write!($h; $($($r)*)?); };
    ($h:expr; opt_f64_u32: $e:expr $(, $($r:tt)*)?) => { $h.write_opt_f64_u32tag($e); digest_write!($h; $($($r)*)?); };
    ($h:expr; opt_str: $e:expr $(, $($r:tt)*)?) => { $h.write_opt_str($e); digest_write!($h; $($($r)*)?); };
    ($h:expr; str: $e:expr $(, $($r:tt)*)?) => { $h.write_str($e); digest_write!($h; $($($r)*)?); };
    ($h:expr; strs: $e:expr $(, $($r:tt)*)?) => { $h.write_strs($e); digest_write!($h; $($($r)*)?); };
    ($h:expr; policy: $e:expr $(, $($r:tt)*)?) => { $h.write_policy($e); digest_write!($h; $($($r)*)?); };
    ($h:expr; list: $e:expr => $f:expr $(, $($r:tt)*)?) => { $h.write_list($e, $f); digest_write!($h; $($($r)*)?); };
    ($h:expr; opt: $e:expr => $f:expr $(, $($r:tt)*)?) => { $h.write_opt($e, $f); digest_write!($h; $($($r)*)?); };
    ($h:expr; call: $f:ident($($a:expr),*) $(, $($r:tt)*)?) => { $f(&mut $h, $($a),*); digest_write!($h; $($($r)*)?); };
}
pub(crate) use digest_write;

fn hash_config(h: &mut Digest128, c: &WorldBenchConfig) {
    digest_write!(*h;
        strs: &c.envs,
        u32s: &[c.resolution[0], c.resolution[1], c.context_len, c.horizon, c.episodes_per_env, c.counterfactual_pairs, c.counterfactual_horizon],
        u64: c.seed, policy: &c.policy, u8: c.entity_color_tol,
        u8: match c.continuous { None => 0, Some(false) => 1, Some(true) => 2 }
    );
}

fn hash_env_report(h: &mut Digest128, e: &WorldEnvReport) {
    let (cf, et) = (&e.counterfactual, &e.entity_tracking);
    digest_write!(*h;
        str: &e.env, str: &e.entry_name, u32s: &[e.resolution[0], e.resolution[1], e.episodes],
        list: &e.horizon.steps => |h, s| { h.write_u32(s.step); h.write_f64s(&s.as_f64s()); },
        list: &e.horizon.anchors => |h, s| { h.write_u32(s.step); h.write_f64s(&s.as_f64s()); },
        f64s: &e.horizon.means(),
        u32s: &[cf.pairs, cf.eligible_pairs, cf.horizon], opt_f64: cf.acs_accuracy,
        f64s: &[cf.acs_divergence, cf.gt_divergence, cf.divergence_ratio],
        opt_f64: et.mean_centroid_err_px, f64s: &[et.presence_precision, et.presence_recall, et.presence_accuracy],
        u64s: &[et.tracked_samples, et.matched_samples],
        opt: e.reward_done.as_ref() => |h, rd| { h.write_u64s(&[rd.reward_samples, rd.nonzero_reward_samples, rd.done_samples]); h.write_opt_f64s(&rd.as_opt_f64s()); }
    );
}

fn hash_summary(h: &mut Digest128, s: &WorldBenchSummary) {
    digest_write!(*h;
        f64s: &s.horizon_means(), opt_f64: s.acs_accuracy,
        f64s: &[s.acs_divergence, s.gt_divergence, s.divergence_ratio],
        opt_f64: s.mean_centroid_err_px, f64: s.presence_accuracy,
        u64: s.tracked_samples, opt_f64s: &s.reward_done_opts()
    );
}
