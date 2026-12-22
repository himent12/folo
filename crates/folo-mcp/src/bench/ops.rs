//! Shared benchmark operations for MCP tools and `folo bench`, returning [`crate::types::bench`] types.
//! Errors carry no front-end hint ([`super::hints::decorate`] supplies one).

use std::io::{BufRead, BufReader, Read};
use std::iter::Peekable;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use folo_api::{
    Bench, BenchContestant, BenchContestantSpec, BenchEntry, BenchEntryStatus, BenchPlan, BenchPrediction,
    BenchResult, CreateBench, StartBenchEntry,
};
use folo_server::bench::{MAX_BOXES, RETRY_PART_HINT};
use http::StatusCode;
use serde_json::Value;

use super::Benchmarks;
use super::hints::ENTRY_COMMANDS;
use crate::errors::Error;
use crate::types::bench::*;

fn invalid_arguments(message: impl Into<String>) -> Error {
    Error::new(StatusCode::BAD_REQUEST, "invalid_arguments", message)
}

/// Most boxes in one part of a predictions file (~15 MB JSON; request limit is 64 MiB).
pub const MAX_PART_BOXES: usize = 200_000;
const MAX_PART_RECORDS: usize = 20_000;
const MAX_PART_BYTES: usize = 32 * 1024 * 1024;
const MAX_RECORD_BYTES: usize = 1024 * 1024;
const DETAIL_CLASSES: usize = 100;

#[derive(Clone, Copy, Debug)]
struct PartLimits {
    records: usize,
    boxes: usize,
    bytes: usize,
}
const PARTS: PartLimits =
    PartLimits { records: MAX_PART_RECORDS, boxes: MAX_PART_BOXES, bytes: MAX_PART_BYTES };

/// Who runs a new entry.
#[derive(Clone, Debug)]
pub enum Contestant {
    /// A model of the store, run by FOLO.
    Model { model_id: String, max_images: Option<u32>, conditions: Option<bool> },
    /// Predictions made elsewhere, read from a file in this process and sent in parts ([`read_predictions`]).
    Predictions { path: PathBuf, scored: bool },
}

impl Benchmarks {
    /// The catalog, compact.
    pub fn catalog_result(&self) -> Result<BenchCatalogResult, Error> {
        let c = self.catalog()?;
        Ok(BenchCatalogResult {
            conditions: c
                .conditions
                .into_iter()
                .map(|c| BenchConditionInfo {
                    id: c.id,
                    group: format!("{:?}", c.group).to_lowercase(),
                    description: c.description,
                })
                .collect(),
            severities: c.severities,
            default_plan: plan_rows(&c.default_plan),
            axes: c.axes.into_iter().map(|a| BenchAxisWeight { axis: a.axis, weight: a.weight }).collect(),
        })
    }

    /// Every benchmark, newest first, as summaries.
    pub fn summaries(&self) -> Result<Vec<BenchSummary>, Error> {
        Ok(self.list()?.into_iter().map(summary).collect())
    }

    /// A benchmark with its plan and leaderboard.
    pub fn detail(&self, id: &str) -> Result<BenchDetail, Error> {
        Ok(detail(self.get(id)?, &self.entries(id)?))
    }

    /// Makes a benchmark (the plan is checked by the store: `folo_bench::check_plan`).
    pub fn create_bench(&self, req: CreateBench) -> Result<BenchDetail, Error> {
        Ok(detail(self.create(req)?, &[]))
    }

    /// Starts an entry (`name` is required for predictions).
    pub fn start(&self, id: &str, who: Contestant, name: Option<String>) -> Result<BenchEntryState, Error> {
        self.start_unless(id, who, name, &AtomicBool::new(false))
    }

    /// [`Benchmarks::start`], with `stop` (Ctrl+C) interrupting predictions uploads cleanly.
    pub fn start_unless(
        &self,
        id: &str,
        who: Contestant,
        name: Option<String>,
        stop: &AtomicBool,
    ) -> Result<BenchEntryState, Error> {
        match who {
            Contestant::Model { model_id, max_images, conditions } => {
                let req = StartBenchEntry {
                    contestant: BenchContestantSpec::Model { model_id },
                    name,
                    max_images,
                    conditions,
                };
                self.state_of(self.start_entry(id, req)?)
            }
            Contestant::Predictions { path, scored } => {
                let name = name.filter(|n| !n.trim().is_empty()).ok_or_else(|| {
                    invalid_arguments("an entry of predictions needs a name for the leaderboard")
                })?;
                let entry = self.submit_in(id, name, scored, &path, PARTS, stop)?;
                Ok(self.state_after_submit(entry))
            }
        }
    }

    /// An entry's state, with its score once it is done.
    pub fn state(&self, id: &str, entry_id: &str) -> Result<BenchEntryState, Error> {
        self.state_of(self.entry(id, entry_id)?)
    }

    /// [`Benchmarks::state`] of an entry already read.
    pub fn state_of(&self, e: BenchEntry) -> Result<BenchEntryState, Error> {
        let result = (e.status == BenchEntryStatus::Done)
            .then(|| self.result(&e.bench_id, &e.id).map(|r| score(&e, r)))
            .transpose()?;
        Ok(state_with_result(e, result))
    }

    fn state_after_submit(&self, mut e: BenchEntry) -> BenchEntryState {
        if e.status != BenchEntryStatus::Done {
            return state_with_result(e, None);
        }
        match self.result(&e.bench_id, &e.id) {
            Ok(r) => {
                let scored = score(&e, r);
                state_with_result(e, Some(scored))
            }
            Err(err) => {
                let score_note = e
                    .score
                    .as_ref()
                    .map(|s| format!(" (score {:.1}{})", s.total, if s.partial { ", partial" } else { "" }))
                    .unwrap_or_default();
                let note = format!(
                    "{} was scored{score_note}, but its detailed result could not be read ({})",
                    named(&e),
                    err.body.message
                );
                e.hint = Some(match e.hint.take() {
                    Some(h) => format!("{note}; {h}"),
                    None => note,
                });
                state_with_result(e, None)
            }
        }
    }

    /// Stops an entry.
    pub fn stop(&self, id: &str, entry_id: &str) -> Result<BenchEntryState, Error> {
        self.state_of(self.stop_entry(id, entry_id)?)
    }

    /// Polls `entry` every `poll` until it ends or `tick` returns false.
    pub fn follow(
        &self,
        id: &str,
        entry_id: &str,
        poll: Duration,
        mut tick: impl FnMut(&BenchEntry) -> bool,
    ) -> Result<BenchEntry, Error> {
        loop {
            let e = self.entry(id, entry_id)?;
            if !e.status.is_active() || !tick(&e) {
                return Ok(e);
            }
            std::thread::sleep(poll);
        }
    }

    fn submit_in(
        &self,
        id: &str,
        name: String,
        scored: bool,
        path: &Path,
        limits: PartLimits,
        stop: &AtomicBool,
    ) -> Result<BenchEntry, Error> {
        check_interrupt(stop)?;
        let (file, shown) = open_predictions_file(path)?;
        let recs = records_numbered_unless(BufReader::new(file), shown.clone(), scored, Some(stop));
        self.submit_numbered_records(id, name, scored, &shown, recs, limits, stop)
    }

    #[allow(clippy::too_many_arguments)]
    fn submit_numbered_records(
        &self,
        id: &str,
        name: String,
        scored: bool,
        shown: &str,
        mut source: impl Iterator<Item = Result<(usize, BenchPrediction), Error>>,
        limits: PartLimits,
        stop: &AtomicBool,
    ) -> Result<BenchEntry, Error> {
        let mut records = std::iter::from_fn(|| match check_interrupt(stop) {
            Ok(()) => source.next(),
            Err(e) => Some(Err(e)),
        })
        .peekable();
        let mut read = || -> Result<(Vec<BenchPrediction>, Vec<usize>), Error> {
            let (lines, part) = next_part_with(&mut records, limits, |(_, r)| r)?.into_iter().unzip();
            check_interrupt(stop)?;
            Ok((part, lines))
        };
        let (first, first_lines) = read()?;
        if first.is_empty() {
            return Err(invalid_arguments(format!("{shown} holds no predictions")));
        }
        let listed = name.trim().to_string();
        let chosen_id = self.supports_upload_safe().then(|| super::fresh_entry_id(id, &listed));
        let req = StartBenchEntry {
            contestant: BenchContestantSpec::External { scored, open: true, predictions: first },
            name: Some(name),
            max_images: None,
            conditions: None,
        };
        let entry = match self.start_entry_with_id(id, req, chosen_id.as_deref()) {
            Ok(e) => e,
            Err(e) => {
                let e = rewrite_part_error(e, shown, &first_lines);
                if start_definitely_refused(&e) {
                    return Err(e);
                }
                if let Some(eid) = chosen_id {
                    let who = format!("entry '{listed}' ({eid})");
                    return Err(with_hint(e, self.clean_up_by_id(id, &eid, &who, false).into_msg()));
                }
                return Err(lost_start(e, &listed));
            }
        };
        let sent: Result<(), Error> = (|| loop {
            let (part, part_lines) = read()?;
            if part.is_empty() {
                return Ok(());
            }
            self.add_predictions(id, &entry.id, part)
                .map_err(|e| rewrite_part_error(e, shown, &part_lines))?;
        })();
        let failed = |mut e: Error| match self.clean_up_by_id(id, &entry.id, &named(&entry), true) {
            CleanUp::Closed(what) => {
                if e.body.hint.as_deref() == Some(RETRY_PART_HINT) {
                    e.body.hint = Some("fix the predictions file and run again".into());
                }
                with_hint(e, what)
            }
            CleanUp::OpenOrUnknown(what) => with_hint(e, what),
        };
        if let Err(e) = sent {
            return Err(failed(e));
        }
        self.finish(id, &entry.id)
            .or_else(|e| if refused(&e) { Err(failed(e)) } else { self.after_finish(id, &entry, e) })
    }

    fn clean_up_by_id(&self, id: &str, entry_id: &str, who: &str, existed: bool) -> CleanUp {
        let classify = |e: &BenchEntry| {
            let msg = left(who, e);
            if e.status.is_active() { CleanUp::OpenOrUnknown(msg) } else { CleanUp::Closed(msg) }
        };
        let is_gone =
            |err: &Error| err.status == StatusCode::NOT_FOUND && err.body.code == "bench_entry_not_found";
        let already_removed = || CleanUp::Closed(format!("{who} was already removed"));
        let removed = || CleanUp::Closed(format!("{who} was removed"));
        let recheck = |on_gone: CleanUp| match self.entry(id, entry_id) {
            Ok(e) => classify(&e),
            Err(ref g) if is_gone(g) => on_gone,
            Err(_) => CleanUp::OpenOrUnknown(unread(who)),
        };
        match self.entry(id, entry_id) {
            Ok(e) if e.status == BenchEntryStatus::Running => {
                if self.supports_upload_safe() {
                    return match self.discard_open_entry(id, entry_id) {
                        Ok(_) => removed(),
                        Err(ref err) if is_gone(err) => already_removed(),
                        Err(ref err)
                            if err.status.is_client_error() && err.body.code != folo_client::NOT_FOLO =>
                        {
                            recheck(already_removed())
                        }
                        Err(_) => recheck(removed()),
                    };
                }
                match self.stop_entry(id, entry_id).or_else(|_| self.entry(id, entry_id)) {
                    Ok(e) if e.status == BenchEntryStatus::Stopped => match self.delete_entry(id, entry_id) {
                        Ok(()) => removed(),
                        Err(ref u) if is_gone(u) => already_removed(),
                        Err(u) => CleanUp::Closed(format!(
                            "{who} is stopped; removing it did not succeed ({})",
                            u.body.message
                        )),
                    },
                    Ok(e) => classify(&e),
                    Err(ref err) if is_gone(err) => already_removed(),
                    Err(_) => CleanUp::OpenOrUnknown(unread(who)),
                }
            }
            Ok(e) => classify(&e),
            Err(ref err) if is_gone(err) => {
                if existed {
                    already_removed()
                } else {
                    CleanUp::OpenOrUnknown(format!("{who} was not found on the server; {ENTRY_COMMANDS}"))
                }
            }
            Err(_) => CleanUp::OpenOrUnknown(unread(who)),
        }
    }

    fn after_finish(&self, id: &str, sent: &BenchEntry, e: Error) -> Result<BenchEntry, Error> {
        let who = named(sent);
        match self.entry(id, &sent.id) {
            Ok(now) if now.status == BenchEntryStatus::Done => Ok(now),
            Ok(now) => Err(with_hint(e, left(&who, &now))),
            Err(_) => Err(with_hint(e, unread(&who))),
        }
    }
}

enum CleanUp {
    Closed(String),
    OpenOrUnknown(String),
}
impl CleanUp {
    fn into_msg(self) -> String {
        match self {
            CleanUp::Closed(s) | CleanUp::OpenOrUnknown(s) => s,
        }
    }
}

const REPEATS_PREDICTION: &str = " repeats prediction ";
const REPEATS_SUFFIX: &str = " with other boxes: answer each image and condition once";

fn rewrite_part_error(mut e: Error, shown: &str, part_lines: &[usize]) -> Error {
    let Some(rest) = e.body.message.strip_prefix("prediction ") else { return e };
    let digits_len = rest.bytes().take_while(u8::is_ascii_digit).count();
    let Some(&line) = rest[..digits_len]
        .parse::<usize>()
        .ok()
        .and_then(|k| k.checked_sub(1))
        .and_then(|i| part_lines.get(i))
    else {
        return e;
    };
    let tail = &rest[digits_len..];
    if !tail.starts_with([' ', ':']) {
        return e;
    }
    let rewritten_tail = tail.strip_suffix(REPEATS_SUFFIX).and_then(|before| {
        let pos = before.rfind(REPEATS_PREDICTION)?;
        let digits = before[..pos].ends_with(')').then(|| &before[pos + REPEATS_PREDICTION.len()..])?;
        let j = (!digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()))
            .then(|| digits.parse::<usize>().ok())
            .flatten()
            .and_then(|k| k.checked_sub(1))?;
        Some(format!("{} repeats line {}{REPEATS_SUFFIX}", &before[..pos], part_lines.get(j)?))
    });
    e.body.message = format!("{shown}: line {line}{}", rewritten_tail.as_deref().unwrap_or(tail));
    e
}

fn refused(e: &Error) -> bool {
    e.status.is_client_error()
        && e.body.code != folo_client::NOT_FOLO
        && !(e.status == StatusCode::CONFLICT && e.body.code == "bench_entry_not_open")
}

fn with_hint(e: Error, what: String) -> Error {
    let (base, has_commands) = match what.strip_suffix(ENTRY_COMMANDS) {
        Some(prefix) => (prefix.strip_suffix("; ").unwrap_or(prefix), true),
        None => (what.as_str(), false),
    };
    let mut hint = match e.body.hint.as_deref() {
        Some(h) => format!("{base}; {h}"),
        None => base.to_string(),
    };
    if has_commands {
        hint.push_str("; ");
        hint.push_str(ENTRY_COMMANDS);
    }
    e.hint(hint)
}

fn state_with_result(e: BenchEntry, result: Option<BenchScoreResult>) -> BenchEntryState {
    let summary_score = e.score.as_ref().map(|s| s.total);
    BenchEntryState {
        benchmark_id: e.bench_id,
        entry_id: e.id,
        name: e.name,
        status: e.status,
        done: e.progress.done,
        total: e.progress.total,
        condition: e.progress.condition,
        severity: e.progress.severity,
        images: e.images,
        conditions: e.conditions,
        missing_classes: e.missing_classes,
        error: e.error,
        hint: e.hint,
        result,
        summary_score,
    }
}

fn named(e: &BenchEntry) -> String {
    format!("entry '{}' ({})", e.name, e.id)
}

fn check_interrupt(stop: &AtomicBool) -> Result<(), Error> {
    if !stop.load(Ordering::Relaxed) {
        return Ok(());
    }
    Err(Error::new(
        StatusCode::SERVICE_UNAVAILABLE,
        "interrupted",
        "interrupted while sending the predictions",
    ))
}

fn left(who: &str, e: &BenchEntry) -> String {
    let state = match e.status {
        BenchEntryStatus::Running => "open or being scored",
        BenchEntryStatus::Queued => "queued",
        BenchEntryStatus::Stopping => "stopping",
        BenchEntryStatus::Done => "done",
        BenchEntryStatus::Failed => "failed",
        BenchEntryStatus::Stopped => "stopped",
    };
    format!("{who} was left: it is {state}; {ENTRY_COMMANDS}")
}

fn unread(who: &str) -> String {
    format!("{who} may be left on the server: its state could not be read; {ENTRY_COMMANDS}")
}

fn start_definitely_refused(e: &Error) -> bool {
    e.body.code != folo_client::NOT_FOLO
        && (e.status.is_client_error() || e.status == StatusCode::NOT_IMPLEMENTED)
}

fn lost_start(e: Error, name: &str) -> Error {
    if start_definitely_refused(&e) {
        return e;
    }
    with_hint(
        e,
        format!(
            "the server may have opened an entry named '{name}': if the benchmark lists it as running, stop it by its id (left open, it expires on its own)"
        ),
    )
}

/// Streams JSON Lines `BenchPrediction` records from `path`, capping each line at [`MAX_RECORD_BYTES`].
pub fn read_predictions(
    path: &Path,
) -> Result<impl Iterator<Item = Result<BenchPrediction, Error>> + use<>, Error> {
    let (file, shown) = open_predictions_file(path)?;
    Ok(records_of_unless(BufReader::new(file), shown, true, None))
}

fn open_predictions_file(path: &Path) -> Result<(std::fs::File, String), Error> {
    let shown = folo_api::json::path(path);
    let file = std::fs::File::open(path).map_err(|e| match e.kind() {
        std::io::ErrorKind::NotFound => {
            Error::new(StatusCode::NOT_FOUND, "path_not_found", format!("{shown} does not exist"))
        }
        _ => Error::new(StatusCode::INTERNAL_SERVER_ERROR, "io_error", format!("reading {shown}: {e}")),
    })?;
    Ok((file, shown))
}

fn records_of_unless<'a, R: BufRead + 'a>(
    reader: R,
    shown: String,
    scored: bool,
    stop: Option<&'a AtomicBool>,
) -> impl Iterator<Item = Result<BenchPrediction, Error>> + 'a {
    records_numbered_unless(reader, shown, scored, stop).map(|r| r.map(|(_, p)| p))
}

fn read_chunk<R: BufRead>(
    reader: &mut R,
    cap: u64,
    buf: &mut Vec<u8>,
    stop: Option<&AtomicBool>,
    n: usize,
    bad: &dyn Fn(String) -> Error,
) -> Result<usize, Error> {
    if let Some(flag) = stop {
        check_interrupt(flag)?;
    }
    reader.take(cap).read_until(b'\n', buf).map_err(|e| {
        if let Some(flag) = stop
            && let Err(ie) = check_interrupt(flag)
        {
            return ie;
        }
        bad(format!("reading line {n}: {e}"))
    })
}

fn records_numbered_unless<'a, R: BufRead + 'a>(
    mut reader: R,
    shown: String,
    scored: bool,
    stop: Option<&'a AtomicBool>,
) -> impl Iterator<Item = Result<(usize, BenchPrediction), Error>> + 'a {
    let mut n = 0usize;
    std::iter::from_fn(move || {
        let bad = |what: String| invalid_arguments(format!("{shown}: {what}"));
        loop {
            n += 1;
            let mut line = Vec::new();
            match read_chunk(&mut reader, MAX_RECORD_BYTES as u64 + 2, &mut line, stop, n, &bad) {
                Ok(0) => return None,
                Ok(_) => {}
                Err(e) => return Some(Err(e)),
            }
            if n == 1
                && !line.ends_with(b"\n")
                && line.starts_with(b"\xEF\xBB\xBF")
                && let Err(e) = read_chunk(&mut reader, 3, &mut line, stop, n, &bad)
            {
                return Some(Err(e));
            }
            let body = match line.strip_suffix(b"\n") {
                Some(b) => b.strip_suffix(b"\r").unwrap_or(b),
                None => &line,
            };
            let body = if n == 1 { body.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(body) } else { body };
            let (long, text) = (body.len() > MAX_RECORD_BYTES, body.trim_ascii());
            if text.is_empty() && !long {
                continue;
            }
            return Some(parse_record(text, long, n, scored, &bad).map(|p| (n, p)));
        }
    })
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct PredictionInput {
    image: String,
    #[serde(default)]
    condition: Option<String>,
    #[serde(default)]
    severity: Option<u8>,
    boxes: Vec<DetectionInput>,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct DetectionInput {
    class: u32,
    #[serde(default = "default_score_one")]
    score: f32,
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
}

fn default_score_one() -> f32 {
    1.0
}

fn parse_record(
    text: &[u8],
    cut: bool,
    n: usize,
    scored: bool,
    bad: &dyn Fn(String) -> Error,
) -> Result<BenchPrediction, Error> {
    let not_a_record = || {
        bad(format!(
            "line {n} is not a record: the file holds one {{\"image\", \"boxes\", ...}} record per line (JSON Lines), not arrays or documents of them"
        ))
    };
    if text.first() != Some(&b'{') {
        return Err(not_a_record());
    }
    if cut {
        return Err(bad(format!("line {n} is longer than the {MAX_RECORD_BYTES} bytes a record may take")));
    }
    let v: Value = serde_json::from_slice(text)
        .map_err(|e| bad(format!("line {n} is not JSON (column {}): {e}", e.column())))?;
    if v.get("predictions").is_some() {
        return Err(not_a_record());
    }
    let raw: PredictionInput = serde_json::from_value(v).map_err(|e| bad(format!("line {n}: {e}")))?;
    if raw.boxes.len() > MAX_BOXES {
        return Err(bad(format!(
            "line {n} has {} boxes; a record carries at most {MAX_BOXES}",
            raw.boxes.len()
        )));
    }
    for (i, b) in raw.boxes.iter().enumerate() {
        let loc = || format!("line {n} (image '{}'), box {}", raw.image, i + 1);
        if ![b.x1, b.y1, b.x2, b.y2].iter().all(|v| v.is_finite()) {
            return Err(bad(format!("{}: a coordinate is not a finite number", loc())));
        }
        if scored && !b.score.is_finite() {
            return Err(bad(format!("{}: score is not a finite number", loc())));
        }
        if b.x2 < b.x1 || b.y2 < b.y1 {
            return Err(bad(format!("{}: x2 {} or y2 {} is less than x1 {} or y1 {}", loc(), b.x2, b.y2, b.x1, b.y1))
                .hint("a box is its corners in pixels: top-left (x1, y1), bottom-right (x2, y2), not x, y, width, height"));
        }
    }
    Ok(BenchPrediction {
        image: raw.image,
        condition: raw.condition,
        severity: raw.severity,
        boxes: raw
            .boxes
            .into_iter()
            .map(|b| folo_api::BenchDetection {
                class: b.class,
                score: if scored { b.score } else { 1.0 },
                x1: b.x1,
                y1: b.y1,
                x2: b.x2,
                y2: b.y2,
            })
            .collect(),
    })
}

fn next_part_with<T>(
    records: &mut Peekable<impl Iterator<Item = Result<T, Error>>>,
    limits: PartLimits,
    pred: impl Fn(&T) -> &BenchPrediction,
) -> Result<Vec<T>, Error> {
    let (mut part, mut boxes, mut bytes) = (Vec::new(), 0usize, 0usize);
    while part.len() < limits.records {
        let size = match records.peek() {
            None => break,
            Some(Ok(item)) => match fit_record(pred(item), boxes, bytes, limits)? {
                Some(s) => s,
                None => break,
            },
            Some(Err(_)) => 0,
        };
        let item = records.next().expect("peeked")?;
        boxes += pred(&item).boxes.len();
        bytes += size;
        part.push(item);
    }
    Ok(part)
}

fn fit_record(
    r: &BenchPrediction,
    boxes: usize,
    bytes: usize,
    limits: PartLimits,
) -> Result<Option<usize>, Error> {
    let size = serde_json::to_vec(r).map_or(0, |b| b.len());
    if r.boxes.len() > limits.boxes || size > limits.bytes {
        return Err(invalid_arguments(format!(
            "a record of {} boxes and {size} bytes is over a part's {} boxes and {} bytes",
            r.boxes.len(),
            limits.boxes,
            limits.bytes
        )));
    }
    Ok((boxes + r.boxes.len() <= limits.boxes && bytes + size <= limits.bytes).then_some(size))
}

pub(super) fn kind_word(c: &BenchContestant) -> &'static str {
    match c {
        BenchContestant::Model { .. } => "model",
        BenchContestant::Agent { .. } => "agent",
        BenchContestant::External => "external",
    }
}

fn plan_rows(plan: &BenchPlan) -> Vec<BenchPlanRow> {
    plan.conditions
        .iter()
        .map(|c| BenchPlanRow {
            condition: c.condition.clone(),
            severities: c.severities.clone(),
            weight: c.weight,
        })
        .collect()
}

pub(crate) fn summary(b: Bench) -> BenchSummary {
    BenchSummary {
        id: b.id,
        name: b.name,
        source_name: b.source_name,
        images: b.images,
        num_classes: b.classes.len(),
        conditions: b.plan.conditions.len(),
        entries: b.entries,
        best: b.best,
        active: b.active,
    }
}

pub(super) fn detail(b: Bench, entries: &[BenchEntry]) -> BenchDetail {
    let leaderboard = entries
        .iter()
        .map(|e| BenchEntryRow {
            id: e.id.clone(),
            name: e.name.clone(),
            kind: kind_word(&e.contestant).into(),
            status: e.status,
            images: e.images,
            score: e.score.as_ref().map(|s| s.total),
            partial: e.score.as_ref().is_some_and(|s| s.partial),
            map50_95: e.map50_95,
            ci95: e.ci95,
            stale: e.fingerprint != b.fingerprint,
        })
        .collect();
    BenchDetail {
        plan: plan_rows(&b.plan),
        classes: b.classes.iter().take(DETAIL_CLASSES).cloned().collect(),
        id: b.id,
        name: b.name,
        description: b.description,
        source: b.source,
        source_name: b.source_name,
        images: b.images,
        boxes: b.boxes,
        seed: b.seed,
        fingerprint: b.fingerprint,
        active: b.active,
        leaderboard,
    }
}

fn score(e: &BenchEntry, r: BenchResult) -> BenchScoreResult {
    let s = e.score.clone().or(r.entry.score.clone());
    let a = r.accuracy;
    BenchScoreResult {
        score: s.as_ref().map_or(0.0, |s| s.total),
        partial: s.as_ref().is_some_and(|s| s.partial),
        axes: s
            .map(|s| s.axes)
            .unwrap_or_default()
            .into_iter()
            .map(|x| BenchAxisValue { axis: x.axis, value: x.value, weight: x.weight })
            .collect(),
        accuracy: BenchAccuracySummary {
            map50_95: a.map50_95,
            ci95: a.ci95,
            map50: a.map50,
            map75: a.map75,
            precision: a.precision,
            recall: a.recall,
            best_conf: a.best_conf,
        },
        conditions: r
            .robustness
            .map(|rb| {
                rb.conditions
                    .into_iter()
                    .map(|c| BenchConditionRow {
                        condition: c.condition,
                        weight: c.weight,
                        retention: c.retention,
                        points: c
                            .points
                            .iter()
                            .map(|p| [p.severity as f32, p.map50_95, p.retention])
                            .collect(),
                    })
                    .collect()
            })
            .unwrap_or_default(),
        ece: r.calibration.map(|c| c.ece),
        mean_iou: r.localization.mean_iou,
        self_labeling: BenchSelfLabelingSummary {
            threshold: r.self_labeling.threshold,
            precision: r.self_labeling.precision,
            recall: r.self_labeling.recall,
            readiness: r.self_labeling.readiness,
        },
        ms_per_image: e.speed.as_ref().map(|s| s.ms_per_image),
    }
}

#[cfg(test)]
#[path = "ops_tests/mod.rs"]
mod tests;
