//! Finite-float report validation and 128-bit FNV-1a deterministic fingerprinting for `folo-bench::omni`.

use folo_api::{OmniDetectionAxis, OmniEvalReport, OmniForecastAxis, OmniStressDetectionAxis, OmniWorldAxis};
use folo_data::world::PolicyKind;

use super::clean_f64;
use crate::omni::config::{OMNI_BENCH_ENGINE_VERSION, OmniBenchConfig};
use crate::omni::stress::OmniStressCondition;
use crate::omni::{OmniBenchError, Result};

pub(super) fn check_report_finite(report: &OmniEvalReport) -> Result<()> {
    let det_ok = report.detection.map50.is_finite()
        && report.detection.map50_95.is_finite()
        && report.detection.precision.is_finite()
        && report.detection.recall.is_finite()
        && report.detection.f1.is_finite();
    let stress_ok = report.stress_detection.iter().all(|s| {
        s.stateless_map50.is_none_or(f64::is_finite)
            && s.temporal_map50.is_finite()
            && s.temporal_map50_95.is_finite()
            && s.recall.is_finite()
            && s.recovery_delta_map50.is_none_or(f64::is_finite)
    });
    let forecast_ok =
        report.forecast.iter().all(|f| f.map50.is_finite() && f.map50_95.is_finite() && f.recall.is_finite());
    let w = &report.world;
    let world_ok = w.psnr_1.is_none_or(f64::is_finite)
        && w.psnr_mean.is_none_or(f64::is_finite)
        && w.ssim_1.is_finite()
        && w.ssim_mean.is_finite()
        && w.copy_last_delta_psnr.is_none_or(f64::is_finite)
        && w.acs_accuracy.is_none_or(f64::is_finite)
        && w.acs_divergence.is_finite()
        && w.object_acs_accuracy.is_none_or(f64::is_finite)
        && w.entity_centroid_err.is_none_or(f64::is_finite)
        && w.entity_f1.is_none_or(f64::is_finite)
        && w.reward_mae.is_none_or(f64::is_finite)
        && w.done_f1.is_none_or(f64::is_finite);
    let sp = &report.speed;
    let speed_ok = sp.detect_ms.is_finite()
        && sp.rollout_step_ms.is_finite()
        && sp.rollout_fps.is_finite()
        && sp.plan_hz.is_none_or(f64::is_finite);
    let mpc_ok = report.mpc_episode_return.is_none_or(f64::is_finite);

    if !(det_ok && stress_ok && forecast_ok && world_ok && speed_ok && mpc_ok) {
        return Err(OmniBenchError::Entry(
            "omni benchmark report contains a non-finite floating-point value".into(),
        ));
    }
    Ok(())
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

#[allow(clippy::too_many_arguments)]
pub(super) fn compute_omni_fingerprint(
    cfg: &OmniBenchConfig,
    env_name: &str,
    active_horizons: &[u32],
    stress_specs: &[(OmniStressCondition, u8)],
    entry_name: &str,
    detection: &OmniDetectionAxis,
    stress_detection: &[OmniStressDetectionAxis],
    forecast: &[OmniForecastAxis],
    world: &OmniWorldAxis,
    mpc_episode_return: Option<f64>,
) -> String {
    // Explicitly excludes wall-clock `speed` timings so the fingerprint is bit-identical across machines.
    let mut h = Digest128::new(0x0A1B_E4C4_5017_0001);
    h.write_u32(OMNI_BENCH_ENGINE_VERSION);
    h.write_str(env_name);
    h.write_u32(cfg.resolution[0]);
    h.write_u32(cfg.resolution[1]);
    h.write_u64(cfg.episodes as u64);
    h.write_u64(cfg.context_len as u64);
    h.write_u64(cfg.horizon as u64);
    h.write_u64(active_horizons.len() as u64);
    for &fh in active_horizons {
        h.write_u32(fh);
    }
    h.write_u64(stress_specs.len() as u64);
    for &(cond, sev) in stress_specs {
        h.write_str(cond.as_str());
        h.write_u8(sev);
    }
    h.write_u64(cfg.counterfactual_pairs as u64);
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
    h.write_u64(cfg.seed);
    h.write_u64(cfg.eval_mpc_episodes as u64);
    if cfg.continuous {
        h.write_u8(1);
    }
    h.write_str(entry_name);

    // Axis 1
    h.write_f64(detection.map50);
    h.write_f64(detection.map50_95);
    h.write_f64(detection.precision);
    h.write_f64(detection.recall);
    h.write_f64(detection.f1);
    h.write_u64(detection.num_frames);

    // Axis 2
    h.write_u64(stress_detection.len() as u64);
    for s in stress_detection {
        h.write_str(&s.condition);
        h.write_u8(s.severity);
        h.write_opt_f64(s.stateless_map50);
        h.write_f64(s.temporal_map50);
        h.write_f64(s.temporal_map50_95);
        h.write_f64(s.recall);
        h.write_opt_f64(s.recovery_delta_map50);
    }

    // Axis 3
    h.write_u64(forecast.len() as u64);
    for f in forecast {
        h.write_u32(f.horizon);
        h.write_f64(f.map50);
        h.write_f64(f.map50_95);
        h.write_f64(f.recall);
    }

    // Axis 4
    h.write_opt_f64(world.psnr_1);
    h.write_opt_f64(world.psnr_mean);
    h.write_f64(world.ssim_1);
    h.write_f64(world.ssim_mean);
    h.write_opt_f64(world.copy_last_delta_psnr);
    h.write_opt_f64(world.acs_accuracy);
    h.write_f64(world.acs_divergence);
    h.write_opt_f64(world.object_acs_accuracy);
    h.write_opt_f64(world.entity_centroid_err);
    h.write_opt_f64(world.entity_f1);
    h.write_opt_f64(world.reward_mae);
    h.write_opt_f64(world.done_f1);

    // Axis 6
    h.write_opt_f64(mpc_episode_return);

    h.finish_hex()
}
