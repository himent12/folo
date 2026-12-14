//! Finite-float report validation and 128-bit FNV-1a deterministic fingerprinting for `folo-bench::omni`.

use folo_api::OmniEvalReport;

use crate::omni::config::{OMNI_BENCH_ENGINE_VERSION, OmniBenchConfig};
use crate::omni::stress::OmniStressCondition;
use crate::omni::{OmniBenchError, Result};
use crate::world::report::Digest128;

pub(super) fn check_report_finite(r: &OmniEvalReport) -> Result<()> {
    let (d, w, sp) = (&r.detection, &r.world, &r.speed);
    let ok = [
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
    ]
    .into_iter()
    .all(f64::is_finite)
        && [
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
        ]
        .into_iter()
        .flatten()
        .all(f64::is_finite)
        && r.stress_detection.iter().all(|s| {
            [s.temporal_map50, s.temporal_map50_95, s.recall].into_iter().all(f64::is_finite)
                && [s.stateless_map50, s.recovery_delta_map50].into_iter().flatten().all(f64::is_finite)
        })
        && r.forecast.iter().all(|f| [f.map50, f.map50_95, f.recall].into_iter().all(f64::is_finite))
        && r.autonomous_forecast
            .iter()
            .all(|f| [f.map50, f.map50_95, f.recall].into_iter().all(f64::is_finite))
        && r.autonomous_world.iter().all(|aw| {
            [aw.ssim_1, aw.ssim_mean].into_iter().all(f64::is_finite)
                && [
                    aw.psnr_1,
                    aw.psnr_mean,
                    aw.copy_last_delta_psnr,
                    aw.entity_centroid_err,
                    aw.entity_f1,
                    aw.action_forecast_accuracy,
                    aw.action_forecast_mae,
                    aw.oracle_gap_map50_h1,
                    aw.oracle_gap_map50_mean,
                ]
                .into_iter()
                .flatten()
                .all(f64::is_finite)
        })
        && r.passive_stress_detection.iter().all(|s| {
            [s.temporal_map50, s.temporal_map50_95, s.recall].into_iter().all(f64::is_finite)
                && [s.stateless_map50, s.recovery_delta_map50].into_iter().flatten().all(f64::is_finite)
        });

    if !ok {
        return Err(OmniBenchError::Entry(
            "omni benchmark report contains a non-finite floating-point value".into(),
        ));
    }
    Ok(())
}

pub(super) fn compute_omni_fingerprint(
    cfg: &OmniBenchConfig,
    active_horizons: &[u32],
    stress_specs: &[(OmniStressCondition, u8)],
    report: &OmniEvalReport,
) -> String {
    // Explicitly excludes wall-clock `speed` timings so the fingerprint is bit-identical across machines.
    let mut h = Digest128::new(0x0A1B_E4C4_5017_0001);
    h.write_u32(OMNI_BENCH_ENGINE_VERSION);
    h.write_str(&report.env_name);
    h.write_u32s(&cfg.resolution);
    h.write_u64s(&[
        cfg.episodes as u64,
        cfg.context_len as u64,
        cfg.horizon as u64,
        active_horizons.len() as u64,
    ]);
    h.write_u32s(active_horizons);
    h.write_u64(stress_specs.len() as u64);
    for &(cond, sev) in stress_specs {
        h.write_str(cond.as_str());
        h.write_u8(sev);
    }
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

    h.write_u64(report.stress_detection.len() as u64);
    for s in &report.stress_detection {
        h.write_str(&s.condition);
        h.write_u8(s.severity);
        h.write_opt_f64(s.stateless_map50);
        h.write_f64s(&[s.temporal_map50, s.temporal_map50_95, s.recall]);
        h.write_opt_f64(s.recovery_delta_map50);
    }

    h.write_u64(report.forecast.len() as u64);
    for f in &report.forecast {
        h.write_u32(f.horizon);
        h.write_f64s(&[f.map50, f.map50_95, f.recall]);
    }

    let w = &report.world;
    h.write_opt_f64s(&[w.psnr_1, w.psnr_mean]);
    h.write_f64s(&[w.ssim_1, w.ssim_mean]);
    h.write_opt_f64s(&[w.copy_last_delta_psnr, w.acs_accuracy]);
    h.write_f64(w.acs_divergence);
    h.write_opt_f64s(&[w.object_acs_accuracy, w.entity_centroid_err, w.entity_f1, w.reward_mae, w.done_f1]);
    h.write_opt_f64(report.mpc_episode_return);
    if cfg.eval_autonomous_forecast {
        h.write_u8(0xA3);
        h.write_u64(report.autonomous_forecast.len() as u64);
        for f in &report.autonomous_forecast {
            h.write_u32(f.horizon);
            h.write_f64s(&[f.map50, f.map50_95, f.recall]);
        }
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
        h.write_u64(report.passive_stress_detection.len() as u64);
        for s in &report.passive_stress_detection {
            h.write_str(&s.condition);
            h.write_u8(s.severity);
            h.write_opt_f64(s.stateless_map50);
            h.write_f64s(&[s.temporal_map50, s.temporal_map50_95, s.recall]);
            h.write_opt_f64(s.recovery_delta_map50);
        }
    }
    h.finish_hex()
}
