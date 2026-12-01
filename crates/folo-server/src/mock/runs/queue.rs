//! The training slot that runs created through the API share.

use std::sync::Arc;
use std::time::{Duration, Instant};

use folo_api::RunStatus;

use crate::store::QueueMove;

use super::{SimRun, Timeline};

/// Plans the training slot shared by the runs in `queue` (front first) as of `now`.
pub fn reschedule(queue: &[Arc<SimRun>], now: Instant) {
    let mut free_at = now;
    let mut starts: Vec<(Arc<SimRun>, Instant)> = Vec::new();
    for run in queue {
        let Timeline::Live(c) = &run.timeline else { continue };
        let mut c = c.lock().unwrap();
        let snap = c.snap(&run.curve, now);
        match snap.status {
            RunStatus::Running | RunStatus::Stopping if snap.started.is_some() => {
                free_at = free_at.max(c.ends_at(&run.curve));
                c.queue = None;
            }
            RunStatus::Queued => {
                let start = free_at.max(c.origin + Duration::from_secs_f64(c.min_start.max(0.0)));
                c.queue_s = start.saturating_duration_since(c.origin).as_secs_f64();
                free_at = start + Duration::from_secs_f64(run.curve.epochs as f64 * c.epoch_s);
                starts.push((run.clone(), start));
            }
            _ => c.queue = None,
        }
    }
    let all: Vec<Instant> = starts.iter().map(|s| s.1).collect();
    for (i, (run, _)) in starts.iter().enumerate() {
        if let Timeline::Live(c) = &run.timeline {
            c.lock().unwrap().queue = Some((all[..i].to_vec(), all.clone()));
        }
    }
}

/// Moves waiting run `id` in `queue` and replans the slot, returning `(from, to, waiting)` if queued.
pub fn move_waiting(queue: &mut Vec<Arc<SimRun>>, id: &str, mv: QueueMove) -> Option<(usize, usize, usize)> {
    let now = Instant::now();
    reschedule(queue, now);
    let (mut waiting, rest): (Vec<_>, Vec<_>) = queue.drain(..).partition(|r| r.snap().queue.is_some());
    let moved = waiting.iter().position(|r| r.id == id).map(|from| {
        let to = mv.target(from, waiting.len());
        let run = waiting.remove(from);
        if mv == QueueMove::Start
            && let Timeline::Live(c) = &run.timeline
        {
            let mut c = c.lock().unwrap();
            c.min_start = now.saturating_duration_since(c.origin).as_secs_f64();
        }
        waiting.insert(to, run);
        (from, to, waiting.len())
    });
    queue.extend(rest);
    queue.extend(waiting);
    reschedule(queue, now);
    moved
}
