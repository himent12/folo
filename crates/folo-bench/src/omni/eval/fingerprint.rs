//! Finite-float report validation and 128-bit FNV-1a deterministic fingerprinting for `folo-bench::omni`.

use folo_api::{OmniEvalReport, OmniForecastAxis, OmniStressDetectionAxis};

use crate::omni::config::{OMNI_BENCH_ENGINE_VERSION, OmniBenchConfig};
use crate::omni::stress::OmniStressCondition;
use crate::omni::{OmniBenchError, Result};
use crate::world::report::{Digest128, all_finite, all_opt_finite};

fn stress_axes_finite(axes: &[OmniStressDetectionAxis]) -> bool {
    axes.iter().all(|s| {
        all_finite(&[s.temporal_map50, s.temporal_map50_95, s.recall])
            && all_opt_finite(&[s.stateless_map50, s.recovery_delta_map50])
    })
}

fn forecast_axes_finite(axes: &[OmniForecastAxis]) -> bool {
    axes.iter().all(|f| all_finite(&[f.map50, f.map50_95, f.recall]))
}

pub(super) fn check_report_finite(r: &OmniEvalReport) -> Result<()> {
    let (d, w, sp) = (&r.detection, &r.world, &r.speed);
    let ok = all_finite(&[
        d.map50,
        d.map50_95,
        d.precision,
        d.recall,
        d.f1,
        w.ssim_1,
        w.ssim_mean,
        w.acs_divergence,
        sp.detect_ms,
        sp.rollout_step_ms,
        sp.rollout_fps,
    ]) && all_opt_finite(&[
        w.psnr_1,
        w.psnr_mean,
        w.copy_last_delta_psnr,
        w.acs_accuracy,
        w.object_acs_accuracy,
        w.entity_centroid_err,
        w.entity_f1,
        w.reward_mae,
        w.done_f1,
        sp.plan_hz,
        r.mpc_episode_return,
    ]) && stress_axes_finite(&r.stress_detection)
        && forecast_axes_finite(&r.forecast)
        && forecast_axes_finite(&r.autonomous_forecast)
        && r.autonomous_world.iter().all(|aw| {
            all_finite(&[aw.ssim_1, aw.ssim_mean])
                && all_opt_finite(&[
                    aw.psnr_1,
                    aw.psnr_mean,
                    aw.copy_last_delta_psnr,
                    aw.entity_centroid_err,
                    aw.entity_f1,
                    aw.action_forecast_accuracy,
                    aw.action_forecast_mae,
                    aw.oracle_gap_map50_h1,
                    aw.oracle_gap_map50_mean,
                ])
        })
        && stress_axes_finite(&r.passive_stress_detection);

    if !ok {
        return Err(OmniBenchError::Entry(
            "omni benchmark report contains a non-finite floating-point value".into(),
        ));
    }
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
    h.write_u32(engine_version);
    h.write_str(env_name);
    h.write_u32s(&cfg.resolution);
    h.write_u64s(&[
        cfg.episodes as u64,
        cfg.context_len as u64,
        cfg.horizon as u64,
        active_horizons.len() as u64,
    ]);
    h.write_u32s(active_horizons);
}

fn write_stress_axes(h: &mut Digest128, axes: &[OmniStressDetectionAxis]) {
    h.write_list(axes, |h, s| {
        h.write_str(&s.condition);
        h.write_u8(s.severity);
        h.write_opt_f64(s.stateless_map50);
        h.write_f64s(&[s.temporal_map50, s.temporal_map50_95, s.recall]);
        h.write_opt_f64(s.recovery_delta_map50);
    });
}

fn write_forecast_axes(h: &mut Digest128, axes: &[OmniForecastAxis]) {
    h.write_list(axes, |h, f| {
        h.write_u32(f.horizon);
        h.write_f64s(&[f.map50, f.map50_95, f.recall]);
    });
}

pub(super) fn compute_omni_fingerprint(
    cfg: &OmniBenchConfig,
    active_horizons: &[u32],
    stress_specs: &[(OmniStressCondition, u8)],
    report: &OmniEvalReport,
) -> String {
    // Explicitly excludes wall-clock `speed` timings so the fingerprint is bit-identical across machines.
    let mut h = Digest128::new(0x0A1B_E4C4_5017_0001);
    write_omni_cfg_prefix(&mut h, OMNI_BENCH_ENGINE_VERSION, &report.env_name, cfg, active_horizons);
    h.write_list(stress_specs, |h, &(cond, sev)| {
        h.write_str(cond.as_str());
        h.write_u8(sev);
    });
    h.write_u64(cfg.counterfactual_pairs as u64);
    h.write_policy(&cfg.policy);
    h.write_u64s(&[cfg.seed, cfg.eval_mpc_episodes as u64]);
    if cfg.continuous {
        h.write_u8(1);
    }
    h.write_str(&report.entry_name);

    let d = &report.detection;
    h.write_f64s(&[d.map50, d.map50_95, d.precision, d.recall, d.f1]);
    h.write_u64(d.num_frames);

    write_stress_axes(&mut h, &report.stress_detection);
    write_forecast_axes(&mut h, &report.forecast);

    let w = &report.world;
    h.write_opt_f64s(&[w.psnr_1, w.psnr_mean]);
    h.write_f64s(&[w.ssim_1, w.ssim_mean]);
    h.write_opt_f64s(&[w.copy_last_delta_psnr, w.acs_accuracy]);
    h.write_f64(w.acs_divergence);
    h.write_opt_f64s(&[w.object_acs_accuracy, w.entity_centroid_err, w.entity_f1, w.reward_mae, w.done_f1]);
    h.write_opt_f64(report.mpc_episode_return);
    if cfg.eval_autonomous_forecast {
        h.write_u8(0xA3);
        write_forecast_axes(&mut h, &report.autonomous_forecast);
        match &report.autonomous_world {
            Some(aw) => {
                h.write_u8(1);
                h.write_opt_f64s(&[aw.psnr_1, aw.psnr_mean]);
                h.write_f64s(&[aw.ssim_1, aw.ssim_mean]);
                h.write_opt_f64s(&[
                    aw.copy_last_delta_psnr,
                    aw.entity_centroid_err,
                    aw.entity_f1,
                    aw.action_forecast_accuracy,
                    aw.action_forecast_mae,
                    aw.oracle_gap_map50_h1,
                    aw.oracle_gap_map50_mean,
                ]);
            }
            None => h.write_u8(0),
        }
    }
    if cfg.eval_passive_stress {
        h.write_u8(0xA2);
        write_stress_axes(&mut h, &report.passive_stress_detection);
    }
    h.finish_hex()
}
