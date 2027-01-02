//! A live run with a long history: the documented frame-time bench for steps and log lines arriving.

use std::time::{Duration, Instant};

use super::test_helpers::AppHarness;
use super::{FoloApp, Route};
use crate::api::*;
use crate::store::{Load, RunData};

const LIVE: &str = "run_a19f";
const OTHER: &str = "run_52e8";
const PLANNED: u32 = 100;

crate::impl_fns! {
    /// A repeatable value in `[0, 1)`.
    fn noise(n: u64) -> f32 => {
        let h = n.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        ((h ^ (h >> 29)).wrapping_mul(0xBF58_476D_1CE4_E5B9) >> 40) as f32 / (1u64 << 24) as f32
    };
    /// Step `n` of a run that logs `spe` steps in each epoch.
    fn step(n: u64, spe: u64) -> Step => {
        let x = n as f32 / spe as f32;
        let part = |i: u64, top: f32| top * ((-x / 18.).exp() + 0.12) * (0.75 + 0.5 * noise(n * 4 + i));
        let (box_, cls, dfl) = (part(0, 2.4), part(1, 3.1), part(2, 1.7));
        Step {
            epoch: ((n - 1) / spe + 1) as u32, step: n, lr: 0.01 * (1. - 0.99 * x / PLANNED as f32),
            loss: Loss { box_, cls, dfl, total: box_ + cls + dfl },
            imgs_per_s: 180. + 40. * noise(n * 4 + 3), eta_s: 3600., steps_per_epoch: spe, epochs: PLANNED,
        }
    };
    fn epoch(n: u32) -> Epoch => {
        let (e, up) = (step(u64::from(n), 1), 1. - (-(n as f32) / 20.).exp());
        let val = ValMetrics { map50: 0.65 * up, map50_95: 0.45 * up, precision: 0.7 * up, recall: 0.6 * up, per_class: vec![], best_f1_conf: Some(0.31) };
        Epoch { epoch: n, train_loss: e.loss, val, duration_s: 60. }
    };
    /// Give `id` a recorded history of `steps` steps, 60 of its 100 epochs in.
    fn install(t: &mut FoloApp, id: &str, steps: u64) -> u64 => {
        let spe = (steps / 60).max(1);
        let r = t.run_item_mut(id);
        (r.steps_per_epoch, r.epochs, r.step, r.epoch) = (spe, PLANNED, steps, 60);
        let metrics = RunMetrics { steps: (1..=steps).map(|n| step(n, spe)).collect(), epochs: (1..=60).map(epoch).collect() };
        t.store.run_data.insert(id.into(), Load::Ready(RunData::new(metrics, spe)));
        spe
    };
    fn log_line(n: u64) -> LogLine => LogLine {
        t: time::format(1_790_000_000 + n as i64),
        level: if n.is_multiple_of(37) { LogLevel::Warn } else { LogLevel::Info },
        message: format!("step {n} · loss {:.4} · lr 0.00812 · 184 img/s", noise(n)),
    };
}

/// The frame time of a page while events arrive. Each row also hashes every frame it drew, so the same bench
/// built from two revisions checks that both paint the same pixels. Run it by hand, in release:
/// `cargo test --release -p folo-desktop bench_live_history -- --ignored --nocapture`.
#[test]
#[ignore]
fn bench_live_history() {
    // `FOLO_BENCH_SCENE="run + step@1000"` runs one row, for a profiler.
    let only = std::env::var("FOLO_BENCH_SCENE").ok();
    let frames = if only.is_some() { 1_500 } else { 60u64 };
    println!("{:<26} {:>8} {:>9} {:>9} {:>9}  pixels", "scene", "steps", "p50", "p95", "first");
    for steps in [1_000u64, 10_000, 100_000] {
        for scene in ["run + step", "run + hover", "run + step + log", "compare + step", "overview + step"] {
            if only.as_deref().is_some_and(|o| o != format!("{scene}@{steps}")) {
                continue;
            }
            let mut h = AppHarness::open_fonts(1280., 1800.);
            let spe = h.act(|t, _| {
                install(t, OTHER, steps);
                install(t, LIVE, steps)
            });
            let route = match scene {
                "compare + step" => Route::RunCompare,
                "overview + step" => Route::Overview,
                _ => Route::Run(LIVE.into()),
            };
            h.act(|t, _| {
                (t.run_compare.ids, t.run_compare.seeded) = (vec![LIVE.into(), OTHER.into()], true);
                let lines = RunLogs { lines: (0..2_000).map(log_line).collect(), total: 2_000 };
                t.store.install_logs(LIVE, Ok(lines));
            });
            let first = Instant::now();
            h.nav(route);
            let first = first.elapsed();
            let (mut times, mut hash) = (Vec::new(), 0xcbf2_9ce4_8422_2325u64);
            for i in 1..=frames {
                h.app.advance_clock(Duration::from_millis(5));
                let start = Instant::now();
                h.update(|t, _, cx| {
                    if scene == "run + hover" {
                        (t.chart_hover_on, t.chart_hover) = (Some("run-loss"), Some(i as f32 / 110.));
                    } else {
                        t.store.apply(LIVE, RunEvent::Step(step(steps + i, spe)));
                        if scene == "run + step + log" {
                            t.store.apply(LIVE, RunEvent::Log(log_line(2_000 + i)));
                        }
                    }
                    cx.notify();
                });
                let frame = h.app.frame(h.window.into());
                times.push(start.elapsed());
                for &px in &frame.pixels {
                    hash = (hash ^ u64::from(px)).wrapping_mul(0x0000_0100_0000_01B3);
                }
            }
            times.sort_unstable();
            let ms = |d: Duration| d.as_secs_f64() * 1000.;
            println!(
                "{scene:<26} {steps:>8} {:>8.2}m {:>8.2}m {:>8.1}m  {hash:016x}",
                ms(times[times.len() / 2]),
                ms(times[times.len() * 95 / 100]),
                ms(first)
            );
        }
    }
}
