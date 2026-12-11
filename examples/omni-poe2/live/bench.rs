//! Synthetic live-tick latency benchmark (`--benchmark-ticks <N>`) for `omni-poe2 live`.

use folo_core::Device;
use folo_data::Image;

use crate::{NUM_ACTIONS, format_vram_stats};

use super::{LiveInferParams, LiveSession};

/// Deterministic synthetic RGB frame (`w × h`) with shifting patterns across ticks.
pub(crate) fn synthetic_live_frame(w: u32, h: u32, tick: usize) -> Image {
    let mut rgb = vec![0u8; (w as usize) * (h as usize) * 3];
    let shift = (tick * 7) % (w.max(1) as usize);
    for y in 0..h as usize {
        for x in 0..w as usize {
            let idx = (y * (w as usize) + x) * 3;
            rgb[idx] = ((x + shift) % 255) as u8;
            rgb[idx + 1] = ((y * 2 + tick * 5) % 255) as u8;
            rgb[idx + 2] = (((x ^ y) + tick * 11) % 255) as u8;
        }
    }
    Image::from_raw(w, h, rgb).expect("synthetic RGB dims match")
}

fn percentile_ms(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p.clamp(0.0, 1.0)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

/// Run `warmup` unmeasured ticks followed by `ticks` measured live inference ticks and report
/// steady-state mean/p50/p95 ms, effective Hz, and cached GPU reflex plan replays.
pub(crate) fn run_benchmark_ticks(
    session: &mut LiveSession,
    ticks: usize,
    warmup: usize,
    device: Device,
) -> Result<(), Box<dyn std::error::Error>> {
    let (w, h) = session.resolution();
    for i in 0..warmup {
        let frame = synthetic_live_frame(w, h, i);
        let params = LiveInferParams {
            hp_pct: 0.78 - 0.02 * ((i % 10) as f32),
            mana_pct: 0.72,
            obs_action: (i % NUM_ACTIONS) as u32,
            obs_flow: 0.25,
            ..LiveInferParams::default()
        };
        let _ = session.infer_frame(frame, params)?;
    }

    let mut totals = Vec::with_capacity(ticks);
    let mut detects = Vec::with_capacity(ticks);
    let mut plans = Vec::with_capacity(ticks);
    let mut last_mode = String::new();
    let replays_before = session.reflex_plan_replays();

    for i in 0..ticks {
        let frame = synthetic_live_frame(w, h, warmup + i);
        let params = LiveInferParams {
            hp_pct: 0.78 - 0.02 * ((i % 10) as f32),
            mana_pct: 0.72,
            obs_action: (i % NUM_ACTIONS) as u32,
            obs_flow: 0.25,
            ..LiveInferParams::default()
        };
        let (resp, _imag) = session.infer_frame(frame, params)?;
        detects.push(resp.detect_ms);
        plans.push(resp.plan_ms);
        totals.push(resp.total_ms);
        last_mode = resp.mode;
    }
    let replays_delta = session.reflex_plan_replays().saturating_sub(replays_before);
    totals.sort_by(|a, b| a.total_cmp(b));
    let mean_total = totals.iter().sum::<f64>() / (totals.len().max(1) as f64);
    let mean_det = detects.iter().sum::<f64>() / (detects.len().max(1) as f64);
    let mean_plan = plans.iter().sum::<f64>() / (plans.len().max(1) as f64);
    let p50 = percentile_ms(&totals, 0.50);
    let p95 = percentile_ms(&totals, 0.95);
    let hz = if mean_total > 1e-6 { 1000.0 / mean_total } else { 0.0 };

    println!(
        "Live benchmark ({ticks} ticks, warmup={warmup}, mode={last_mode}, {w}x{h}): mean={mean_total:.2} ms (detect={mean_det:.2} ms, plan={mean_plan:.2} ms) | p50={p50:.2} ms | p95={p95:.2} ms | {hz:.2} Hz | reflex_replays={replays_delta}"
    );
    if let Some(refusal) = session.reflex_plan_refusal() {
        eprintln!("  [reflex plan refusal] {refusal}");
    }
    if let Some(vram) = format_vram_stats(device) {
        eprintln!("  {vram}");
    }
    Ok(())
}
