//! Finite-float report validation and 128-bit FNV-1a deterministic fingerprinting for `folo-bench::omni`.

use folo_api::{OmniEvalReport, OmniForecastAxis, OmniStressDetectionAxis};

use crate::omni::config::{OMNI_BENCH_ENGINE_VERSION, OmniBenchConfig};
use crate::omni::stress::OmniStressCondition;
use crate::omni::{OmniBenchError, Result};
use crate::world::report::{Digest128, digest_write, is_finite_all};

fn stress_axes_finite(axes: &[OmniStressDetectionAxis]) -> bool {
    axes.iter().all(|s| is_finite_all!(s.temporal_map50, s.temporal_map50_95, s.recall; s.stateless_map50, s.recovery_delta_map50))
}

fn forecast_axes_finite(axes: &[OmniForecastAxis]) -> bool {
    axes.iter().all(|f| is_finite_all!(f.map50, f.map50_95, f.recall))
}

pub(super) fn check_report_finite(r: &OmniEvalReport) -> Result<()> {
    let (d, w, sp) = (&r.detection, &r.world, &r.speed);
    let ok = is_finite_all!(
        d.map50, d.map50_95, d.precision, d.recall, d.f1, w.ssim_1, w.ssim_mean, w.acs_divergence, sp.detect_ms, sp.rollout_step_ms, sp.rollout_fps;
        w.psnr_1, w.psnr_mean, w.copy_last_delta_psnr, w.acs_accuracy, w.object_acs_accuracy, w.entity_centroid_err, w.entity_f1, w.reward_mae, w.done_f1, sp.plan_hz, r.mpc_episode_return
    ) && stress_axes_finite(&r.stress_detection)
        && forecast_axes_finite(&r.forecast)
        && forecast_axes_finite(&r.autonomous_forecast)
        && r.autonomous_world.iter().all(|aw| {
            is_finite_all!(aw.ssim_1, aw.ssim_mean;
                aw.psnr_1, aw.psnr_mean, aw.copy_last_delta_psnr, aw.entity_centroid_err, aw.entity_f1,
                aw.action_forecast_accuracy, aw.action_forecast_mae, aw.oracle_gap_map50_h1, aw.oracle_gap_map50_mean)
        })
        && stress_axes_finite(&r.passive_stress_detection);
    crate::ensure!(
        ok,
        OmniBenchError::Entry("omni benchmark report contains a non-finite floating-point value".into())
    );
    Ok(())
}

/// Writes the shared `OmniBenchConfig` header (`engine_version`, `env_name`, `resolution`,
/// episode/context/horizon counts, and `active_horizons`) into `h`.
pub(super) fn write_omni_cfg_prefix(
    h: &mut Digest128,
    engine_version: u32,
    env_name: &str,
    cfg: &OmniBenchConfig,
    active_horizons: &[u32],
) {
    digest_write!(*h;
        u32: engine_version, str: env_name, u32s: &cfg.resolution,
        u64s: &[cfg.episodes as u64, cfg.context_len as u64, cfg.horizon as u64, active_horizons.len() as u64],
        u32s: active_horizons
    );
}

fn write_stress_axes(h: &mut Digest128, axes: &[OmniStressDetectionAxis]) {
    h.write_list(axes, |h, s| {
        digest_write!(*h; str: &s.condition, u8: s.severity, opt_f64: s.stateless_map50, f64s: &[s.temporal_map50, s.temporal_map50_95, s.recall], opt_f64: s.recovery_delta_map50);
    });
}

fn write_forecast_axes(h: &mut Digest128, axes: &[OmniForecastAxis]) {
    h.write_list(axes, |h, f| {
        digest_write!(*h; u32: f.horizon, f64s: &[f.map50, f.map50_95, f.recall]);
    });
}

pub(super) fn compute_omni_fingerprint(
    cfg: &OmniBenchConfig,
    active_horizons: &[u32],
    stress_specs: &[(OmniStressCondition, u8)],
    r: &OmniEvalReport,
) -> String {
    // Explicitly excludes wall-clock `speed` timings so the fingerprint is bit-identical across machines.
    let mut h = Digest128::new(0x0A1B_E4C4_5017_0001);
    write_omni_cfg_prefix(&mut h, OMNI_BENCH_ENGINE_VERSION, &r.env_name, cfg, active_horizons);
    let (d, w) = (&r.detection, &r.world);
    digest_write!(h;
        list: stress_specs => |h, &(c, s)| { h.write_str(c.as_str()); h.write_u8(s); },
        u64: cfg.counterfactual_pairs as u64, policy: &cfg.policy, u64s: &[cfg.seed, cfg.eval_mpc_episodes as u64]
    );
    if cfg.continuous {
        h.write_u8(1);
    }
    digest_write!(h;
        str: &r.entry_name, f64s: &[d.map50, d.map50_95, d.precision, d.recall, d.f1], u64: d.num_frames,
        call: write_stress_axes(&r.stress_detection), call: write_forecast_axes(&r.forecast),
        opt_f64s: &[w.psnr_1, w.psnr_mean], f64s: &[w.ssim_1, w.ssim_mean],
        opt_f64s: &[w.copy_last_delta_psnr, w.acs_accuracy], f64: w.acs_divergence,
        opt_f64s: &[w.object_acs_accuracy, w.entity_centroid_err, w.entity_f1, w.reward_mae, w.done_f1],
        opt_f64: r.mpc_episode_return
    );
    if cfg.eval_autonomous_forecast {
        digest_write!(h;
            u8: 0xA3, call: write_forecast_axes(&r.autonomous_forecast),
            opt: r.autonomous_world.as_ref() => |h, aw| {
                digest_write!(*h; opt_f64s: &[aw.psnr_1, aw.psnr_mean], f64s: &[aw.ssim_1, aw.ssim_mean],
                    opt_f64s: &[aw.copy_last_delta_psnr, aw.entity_centroid_err, aw.entity_f1, aw.action_forecast_accuracy, aw.action_forecast_mae, aw.oracle_gap_map50_h1, aw.oracle_gap_map50_mean]);
            }
        );
    }
    if cfg.eval_passive_stress {
        digest_write!(h; u8: 0xA2, call: write_stress_axes(&r.passive_stress_detection));
    }
    h.finish_hex()
}
