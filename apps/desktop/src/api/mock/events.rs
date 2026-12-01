//! A run's live event stream: a local run's steps, epochs and log, and a cloud run's phases.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::time::{Duration, Instant};

use crate::api::time;
use crate::api::*;

use super::training::{Curve, epoch_line};
use super::{MockBackend, STEP_DT, find_run, log_line};

fn send_status(tx: &Sender<RunEvent>, status: RunStatus, epochs: u32, spe: u64) {
    let _ = tx.send(RunEvent::Status(StatusEvent::new(status, None).with_length(epochs, spe)));
}

/// Emits step, epoch, and optional epoch-log events for `sent + 1..=target`. Returns `false` if receiver closed.
fn emit_steps(
    tx: &Sender<RunEvent>,
    curve: &Curve,
    spe: u64,
    epochs: u32,
    sent: &mut u64,
    target: u64,
    mut log_time: impl FnMut(u64, u32) -> Option<String>,
) -> bool {
    while *sent < target {
        *sent += 1;
        if tx.send(RunEvent::Step(curve.step(*sent))).is_err() {
            return false;
        }
        if (*sent).is_multiple_of(spe) {
            let e = (*sent / spe) as u32;
            let ep = curve.epoch(e);
            let msg = epoch_line(e, epochs, &ep);
            if tx.send(RunEvent::Epoch(ep)).is_err() {
                return false;
            }
            if let Some(t) = log_time(*sent, e)
                && tx.send(RunEvent::Log(log_line(t, LogLevel::Info, msg))).is_err()
            {
                return false;
            }
        }
    }
    true
}

impl MockBackend {
    pub(super) fn events_for(&self, id: &str) -> ApiResult<Subscription> {
        self.check()?;
        let (tx, rx) = channel();
        let (sub, cancel) = Subscription::new(rx);
        let (live, curve, spe, epochs, snap, log_mark, cloud) = {
            let runs = self.runs.lock().unwrap();
            let f = find_run(&runs, id)?;
            (
                f.live,
                f.curve.clone(),
                f.run.steps_per_epoch,
                f.run.epochs,
                Self::snapshot(f),
                f.logs.len(),
                f.cloud.is_some(),
            )
        };
        send_status(&tx, snap.status, epochs, spe);
        if cloud && !self.frozen {
            self.stream_cloud(id, snap, curve, log_mark, tx, cancel);
            return Ok(sub);
        }
        let Some((base, at)) = live else { return Ok(sub) };
        let (total, start_secs, runs, run_id) =
            (epochs as u64 * spe, self.sim_now(), self.runs.clone(), id.to_string());
        let mut sent = (base + (at.elapsed().as_secs_f64() / STEP_DT) as u64).min(total);
        std::thread::spawn(move || {
            loop {
                std::thread::sleep(Duration::from_millis(100));
                if cancel.load(Ordering::Relaxed) {
                    return;
                }
                let (target, stop) = {
                    let runs = runs.lock().unwrap();
                    match runs.iter().find(|f| f.run.id == run_id) {
                        None => (sent, Some(Vec::new())),
                        Some(f) if f.live.is_none() => (
                            f.step.min(total),
                            Some(f.logs.get(log_mark..).map(<[LogLine]>::to_vec).unwrap_or_default()),
                        ),
                        Some(f) => (Self::current_step(f), None),
                    }
                };
                if let Some(lines) = stop {
                    let _ = emit_steps(&tx, &curve, spe, epochs, &mut sent, target, |_, _| None);
                    for l in lines {
                        let _ = tx.send(RunEvent::Log(l));
                    }
                    send_status(&tx, RunStatus::Stopped, epochs, spe);
                    return;
                }
                if !emit_steps(&tx, &curve, spe, epochs, &mut sent, target, |_, _| {
                    Some(time::format(start_secs + at.elapsed().as_secs() as i64))
                }) {
                    return;
                }
                if sent >= total {
                    send_status(&tx, RunStatus::Completed, epochs, spe);
                    return;
                }
            }
        });
        Ok(sub)
    }

    fn stream_cloud(
        &self,
        id: &str,
        first: Run,
        curve: Curve,
        log_mark: usize,
        tx: Sender<RunEvent>,
        cancel: Arc<AtomicBool>,
    ) {
        let (runs, run_id, clock) = (self.runs.clone(), id.to_string(), self.clock);
        std::thread::spawn(move || {
            let (spe, epochs) = (first.steps_per_epoch, first.epochs);
            let (mut sent, mut status, mut logs) = (first.step, first.status, log_mark);
            let (mut cloud, mut cloud_at) = (first.cloud, Instant::now());
            loop {
                std::thread::sleep(Duration::from_millis(100));
                if cancel.load(Ordering::Relaxed) {
                    return;
                }
                let now = {
                    let mut runs = runs.lock().unwrap();
                    let Some(f) = runs.iter_mut().find(|f| f.run.id == run_id) else { return };
                    super::training::log_cloud_end(f);
                    let now = Self::snapshot(f);
                    let sim = f.cloud.as_ref();
                    let _ = emit_steps(&tx, &curve, spe, epochs, &mut sent, now.step, |st, e| {
                        sim.is_none_or(|s| e > s.read.1).then(|| {
                            sim.map_or_else(|| time::format(clock.now() as i64), |s| s.at(s.step_at(st)))
                        })
                    });
                    logs = logs.max(sim.map_or(0, |s| s.read.0));
                    for l in f.logs.iter().skip(logs) {
                        let _ = tx.send(RunEvent::Log(l.clone()));
                    }
                    logs = logs.max(f.logs.len());
                    now
                };
                let phase_changed = now.cloud.as_ref().map(|c| c.phase) != cloud.as_ref().map(|c| c.phase);
                if now.cloud != cloud && (phase_changed || cloud_at.elapsed() >= Duration::from_secs(1)) {
                    cloud.clone_from(&now.cloud);
                    cloud_at = Instant::now();
                    if let Some(c) = cloud.clone()
                        && tx.send(RunEvent::Cloud(Box::new(c))).is_err()
                    {
                        return;
                    }
                }
                if now.status != status {
                    status = now.status;
                    let ev = StatusEvent::new(status, now.error.clone())
                        .with_length(epochs, spe)
                        .with_error_code(now.error_code.clone());
                    let _ = tx.send(RunEvent::Status(ev));
                }
                if !status.is_active() && cloud.as_ref().is_some_and(|c| c.phase == CloudPhase::Released) {
                    return;
                }
            }
        });
    }
}
