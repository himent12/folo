//! The trainer's event stream: docs/API.md's `status`, `step`, `epoch` and `log` objects.

use std::io::Write;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use folo_api::{LogLevel, LogLine, RunEvent, RunStatus, StatusEvent};
use serde_json::Value;

use super::trackers::TrackerSet;

/// Receives the trainer's events (steps rate-limited by `step_interval`).
pub type EventSink = Box<dyn FnMut(&RunEvent) + Send>;

/// An [`EventSink`] that forwards every event into a channel.
pub fn channel_sink(tx: std::sync::mpsc::Sender<RunEvent>) -> EventSink {
    Box::new(move |e| {
        let _ = tx.send(e.clone());
    })
}

/// An event as one JSON object with `"event"` first (`metrics.jsonl` and `folo train --json`).
pub fn event_record(e: &RunEvent) -> Value {
    let mut map = serde_json::Map::new();
    map.insert("event".into(), Value::String(e.name().into()));
    if let Value::Object(o) = serde_json::from_str::<Value>(&e.data_json()).expect("event payloads are JSON")
    {
        map.extend(o);
    }
    Value::Object(map)
}

/// Seconds since the Unix epoch as RFC 3339 UTC with second precision.
pub fn rfc3339_now() -> String {
    let secs = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs()) as i64;
    let (days, tod) = (secs.div_euclid(86_400), secs.rem_euclid(86_400));
    let z = days + 719_468;
    let (era, doe) = (z.div_euclid(146_097), z.rem_euclid(146_097));
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", tod / 3600, (tod / 60) % 60, tod % 60)
}

pub(crate) struct Emitter {
    sink: Option<EventSink>,
    file: Option<std::io::BufWriter<std::fs::File>>,
    step_interval: Duration,
    last_step: Option<Instant>,
    length: (u32, u64),
    held: Option<Vec<Held>>,
    /// Records for other tools (`TrainConfig::trackers`), if the run has any.
    pub(crate) trackers: Option<TrackerSet>,
}

enum Held {
    Emit(RunEvent),
    Step(RunEvent, bool),
}

impl Emitter {
    pub(crate) fn new(
        sink: Option<EventSink>,
        file: Option<std::io::BufWriter<std::fs::File>>,
        step_interval: Duration,
        length: (u32, u64),
    ) -> Self {
        Self { sink, file, step_interval, last_step: None, length, held: None, trackers: None }
    }
    pub(crate) fn hold(&mut self) {
        self.held.get_or_insert_with(Vec::new);
    }
    pub(crate) fn release(&mut self, first: Option<RunEvent>) {
        let held = self.held.take().unwrap_or_default();
        if let Some(e) = first {
            self.emit(e);
        }
        for h in held {
            match h {
                Held::Emit(e) => self.emit(e),
                Held::Step(e, force) => self.step(e, force),
            }
        }
    }
    pub(crate) fn release_dropping(&mut self) {
        self.held = None;
    }
    fn write(&mut self, e: &RunEvent) {
        if let Some(f) = &mut self.file
            && (serde_json::to_writer(&mut *f, &event_record(e)).is_err() || writeln!(f).is_err())
        {
            self.file = None;
        }
    }
    pub(crate) fn emit(&mut self, e: RunEvent) {
        if let Some(h) = &mut self.held {
            return h.push(Held::Emit(e));
        }
        self.write(&e);
        if let Some(f) = &mut self.file {
            let _ = f.flush();
        }
        if let Some(s) = &mut self.sink {
            s(&e);
        }
        let warnings = self.trackers.as_mut().map_or_else(Vec::new, |t| t.observe(&e));
        for w in warnings {
            self.log(LogLevel::Warn, w);
        }
    }
    pub(crate) fn step(&mut self, e: RunEvent, force: bool) {
        if let Some(h) = &mut self.held {
            return h.push(Held::Step(e, force));
        }
        self.write(&e);
        let now = Instant::now();
        if force || self.last_step.is_none_or(|t| now.duration_since(t) >= self.step_interval) {
            self.last_step = Some(now);
            if let Some(s) = &mut self.sink {
                s(&e);
            }
        }
    }
    pub(crate) fn status(&mut self, status: RunStatus, error: Option<String>) {
        self.emit(RunEvent::Status(
            StatusEvent::new(status, error).with_length(self.length.0, self.length.1),
        ));
    }
    /// The end of a run that did not fail, with the reason if it stopped by itself.
    pub(crate) fn ended(&mut self, status: RunStatus, reason: Option<&str>) {
        self.emit(RunEvent::Status(
            StatusEvent::new(status, None)
                .with_length(self.length.0, self.length.1)
                .with_stopped_reason(reason.map(str::to_string)),
        ));
    }
    pub(crate) fn failed(&mut self, code: &str, message: String) {
        self.emit(RunEvent::Status(
            StatusEvent::new(RunStatus::Failed, Some(message))
                .with_length(self.length.0, self.length.1)
                .with_error_code(Some(code.to_string())),
        ));
    }
    pub(crate) fn log(&mut self, level: LogLevel, message: impl Into<String>) {
        self.emit(RunEvent::Log(LogLine { t: rfc3339_now(), level, message: message.into() }));
    }
}
