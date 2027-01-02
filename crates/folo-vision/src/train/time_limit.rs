//! The time limit of a run ([`TrainConfig::max_time_secs`](super::TrainConfig::max_time_secs)).
//!
//! The clock starts with [`Trainer::run`], also for a resumed run. A run whose time is up stops like one that was asked
//! to stop: `last.folo` is the state after the last whole epoch, and a resume continues from there with the same bits.
//! So that little work is lost, no epoch starts that would not end in time. The first epoch after a start or a resume
//! always ends, so each run gets further. Without a run folder there is no `last.folo`, and a run stops only between
//! epochs, where it can go on or be saved.

use std::time::Instant;

use super::Trainer;
use super::epoch::Clock;

crate::pub_structs! {
    pub(super) struct TimeLimit {
        pub(super) secs: Option<f64>,
        started: Instant,
        first_epoch: u32 => "Epochs completed before the start.",
        pub(super) reached: bool => "The limit has ended the run.",
        #[cfg(test)] pub(super) clock: Option<Box<dyn Fn() -> f64 + Send>> => "Seconds since the start, for tests.",
    }
}

impl TimeLimit {
    pub(super) fn new(secs: Option<f64>) -> Self {
        Self {
            secs,
            started: Instant::now(),
            first_epoch: 0,
            reached: false,
            #[cfg(test)]
            clock: None,
        }
    }

    pub(super) fn start(&mut self, epoch: u32) {
        (self.started, self.first_epoch, self.reached) = (Instant::now(), epoch, false);
    }

    fn elapsed(&self) -> f64 {
        #[cfg(test)]
        if let Some(clock) = &self.clock {
            return clock();
        }
        self.started.elapsed().as_secs_f64()
    }
}

crate::short_fns!(
    fn span(secs: f64) -> String => match secs { s if s < 120.0 => format!("{s:.1} s"), s if s < 7200.0 => format!("{:.0} min", s / 60.0), s => format!("{:.1} h", s / 3600.0), } => "`secs` for a log line.";
);

impl Trainer {
    /// Whether the run has to stop inside the current epoch, which needs a `last.folo` of this run. The workers of a
    /// swarm would have to agree on the batch, so a swarm looks at the time only between epochs.
    pub(super) fn out_of_time(&mut self) -> bool {
        let saved = self.epoch > self.time.first_epoch && self.opts_dir.is_some();
        let Some(limit) = self.time.secs.filter(|_| saved && self.swarm.is_none()) else { return false };
        if self.time.elapsed() < limit {
            return false;
        }
        self.time.reached = true;
        self.log_info(format!(
            "the time limit of {} is over in epoch {}; the run ends with the state after epoch {}",
            span(limit),
            self.epoch + 1,
            self.epoch
        ));
        true
    }

    /// Whether the run has to stop after an epoch, because the next one would not end in time.
    pub(super) fn no_time_for_next_epoch(&mut self, clock: &Clock) -> bool {
        let Some(limit) = self.time.secs.filter(|_| self.epoch < self.cfg.epochs) else { return false };
        let (left, next) = (limit - self.time.elapsed(), self.epoch_seconds(self.epoch, clock));
        if left > next {
            return false;
        }
        self.time.reached = true;
        let why = if left > 0.0 {
            format!("the next epoch takes about {} and only {} are left", span(next), span(left))
        } else {
            "it is over".into()
        };
        self.log_info(format!("the run ends at its time limit of {}: {why}", span(limit)));
        true
    }
}
