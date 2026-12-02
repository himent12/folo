//! External predictions import: parsing JSON/JSONL prediction files, validating every record
//! against the benchmark before upload, chunking large files into bounded pass-by-pass parts,
//! and submitting single-shot or multi-part external entries.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use folo_ui::{AppContext, Context, Focusable, Window};
use serde::Deserialize;

use super::ExternalEntryForm;
use crate::api::*;
use crate::app::FoloApp;
use crate::input::TextInput;
use crate::ui::Tone;

/// Payloads over 8 MiB of estimated JSON go as an open entry filled in parts (matches Studio).
pub const PART_BYTES: usize = 8 * 1024 * 1024;
/// Maximum boxes allowed in a single prediction record (matches `folo-server`).
pub const MAX_BOXES_PER_RECORD: usize = 1000;
/// Maximum length of an external entry's leaderboard name.
pub const BENCH_NAME_MAX: usize = 80;

/// Summary of a validated external predictions file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExternalSummary {
    pub images: usize,
    pub conditions: Vec<String>,
    pub missing_conditions: Vec<String>,
    pub boxes: usize,
    pub has_scores: bool,
    pub record_count: usize,
    pub parts_count: usize,
}

/// Validated predictions ready to send to `/api/bench`.
#[derive(Clone, Debug)]
pub struct CheckedExternal {
    pub predictions: Arc<Vec<BenchPrediction>>,
    pub summary: ExternalSummary,
    pub checked_scored: bool,
}

#[derive(Deserialize)]
struct RawDetection {
    class: i64,
    #[serde(default)]
    score: Option<f64>,
    x1: f64,
    y1: f64,
    x2: f64,
    y2: f64,
}

#[derive(Deserialize)]
struct RawPrediction {
    image: String,
    #[serde(default)]
    condition: Option<String>,
    #[serde(default)]
    severity: Option<i64>,
    boxes: Vec<RawDetection>,
}

#[derive(Deserialize)]
struct RawWrapper {
    predictions: Vec<RawPrediction>,
}

/// Raw parsed records before benchmark-specific validation.
pub struct ParsedExternal {
    records: Vec<RawPrediction>,
    pub has_scores: bool,
}

macro_rules! bail {
    ($($arg:tt)*) => {
        return Err(format!($($arg)*))
    };
}

fn strip_tail<'a>(s: &'a str, tails: &[&str]) -> &'a str {
    let lower = s.to_ascii_lowercase();
    tails.iter().find_map(|t| lower.ends_with(t).then(|| &s[..s.len() - t.len()])).unwrap_or(s)
}

/// Suggests a leaderboard name from a predictions file name (`yolo26n-predictions.json` -> `yolo26n`).
pub fn suggest_external_name(filename: &str) -> String {
    let stem = strip_tail(filename.trim(), &[".jsonl", ".json"]);
    let trimmed = strip_tail(
        stem,
        &["-predictions", "_predictions", " predictions", "-prediction", "_prediction", " prediction"],
    )
    .trim();
    if trimmed.is_empty() { "external".into() } else { trimmed.chars().take(BENCH_NAME_MAX).collect() }
}

/// Parses a JSON (`{ "predictions": [...] }` or `[...]`) or JSONL predictions file.
pub fn parse_predictions_text(text: &str) -> Result<ParsedExternal, String> {
    let trimmed = text.trim_start_matches('\u{feff}').trim();
    if trimmed.is_empty() {
        return Err("The file is empty.".into());
    }
    let records: Vec<RawPrediction> = if trimmed.starts_with('[') {
        serde_json::from_str(trimmed).map_err(|e| format!("Invalid JSON predictions array: {e}"))?
    } else if trimmed.starts_with('{') {
        serde_json::from_str::<RawWrapper>(trimmed).map(|w| w.predictions).or_else(|_| {
            trimmed
                .lines()
                .enumerate()
                .filter_map(|(n, line)| {
                    let l = line.trim();
                    (!l.is_empty()).then(|| {
                        serde_json::from_str(l).map_err(|e| {
                            if n == 0 {
                                format!("Expected {{\"predictions\": [...]}}, a JSON array, or JSONL records ({e}).")
                            } else {
                                format!("Line {}: invalid prediction JSON ({e}).", n + 1)
                            }
                        })
                    })
                })
                .collect()
        })?
    } else {
        return Err(
            "Expected a JSON object with a \"predictions\" array, a JSON array, or JSONL records.".into()
        );
    };
    let has_scores = records.iter().any(|r| r.boxes.iter().any(|b| b.score.is_some()));
    Ok(ParsedExternal { records, has_scores })
}

#[inline]
fn canonical_bits(v: f32) -> u32 {
    if v == 0.0 { 0.0f32.to_bits() } else { v.to_bits() }
}

fn boxes_digest(boxes: &[BenchDetection], scored: bool) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    let mut eat = |v: u64| {
        for b in v.to_le_bytes() {
            h = (h ^ b as u64).wrapping_mul(0x0100_0000_01B3);
        }
    };
    eat(boxes.len() as u64);
    for d in boxes {
        eat(d.class as u64);
        eat(if scored { canonical_bits(d.score) as u64 } else { 0 });
        for v in [d.x1, d.y1, d.x2, d.y2] {
            eat(canonical_bits(v) as u64);
        }
    }
    h
}

/// Conservative JSON byte estimate for one record (matches Studio's `recordBytes`).
pub fn record_bytes(p: &BenchPrediction) -> usize {
    48 + p.image.len() + p.condition.as_ref().map_or(0, |c| c.len() + 16) + p.boxes.len() * 112
}

/// Estimated JSON size for a slice of prediction records.
pub fn estimate_prediction_bytes(preds: &[BenchPrediction]) -> usize {
    preds.iter().map(record_bytes).sum::<usize>() + 32
}

/// Splits `predictions` into pass-by-pass chunks capped at `max_bytes`.
pub fn parts_of(
    predictions: &[BenchPrediction],
    plan: &BenchPlan,
    max_bytes: usize,
) -> Vec<Vec<BenchPrediction>> {
    let mut order = HashMap::from([((String::new(), None), 0usize)]);
    for c in &plan.conditions {
        for &s in &c.severities {
            let next = order.len();
            order.entry((c.condition.clone(), Some(s))).or_insert(next);
        }
    }
    let mut passes: HashMap<(String, Option<u8>), Vec<BenchPrediction>> = HashMap::new();
    for p in predictions {
        let key = p.condition.as_ref().map_or((String::new(), None), |c| (c.clone(), p.severity));
        passes.entry(key).or_default().push(p.clone());
    }
    let mut keys: Vec<_> = passes.keys().cloned().collect();
    let fallback = order.len();
    keys.sort_by(|a, b| {
        order
            .get(a)
            .copied()
            .unwrap_or(fallback)
            .cmp(&order.get(b).copied().unwrap_or(fallback))
            .then_with(|| a.cmp(b))
    });
    let mut out = Vec::new();
    for k in keys {
        let (mut part, mut size) = (Vec::new(), 32usize);
        for p in passes.remove(&k).unwrap_or_default() {
            let b = record_bytes(&p);
            if !part.is_empty() && size + b > max_bytes {
                out.push(std::mem::take(&mut part));
                size = 32;
            }
            part.push(p);
            size += b;
        }
        if !part.is_empty() {
            out.push(part);
        }
    }
    out
}

/// Checks that every box score in `predictions` is finite and in `0.0..=1.0`.
pub fn validate_box_scores(predictions: &[BenchPrediction]) -> Result<(), String> {
    for (i, p) in predictions.iter().enumerate() {
        for (bi, b) in p.boxes.iter().enumerate() {
            if !b.score.is_finite() || !(0.0..=1.0).contains(&b.score) {
                bail!("Record {}, box {}: score {} must be between 0 and 1.", i + 1, bi + 1, b.score);
            }
        }
    }
    Ok(())
}

fn validate_record_condition(
    idx: usize,
    cond: Option<String>,
    sev: Option<i64>,
    planned: &HashMap<&str, &[u8]>,
    catalog_ids: &[String],
) -> Result<(Option<String>, Option<u8>), String> {
    match (cond, sev) {
        (None, None) => Ok((None, None)),
        (None, Some(_)) => bail!("Record {idx}: \"severity\" without a \"condition\"."),
        (Some(c), None) => bail!("Record {idx}: condition \"{c}\" needs a \"severity\"."),
        (Some(c), Some(s)) => {
            if !catalog_ids.is_empty() && !catalog_ids.iter().any(|x| x == &c) {
                bail!("Record {idx}: unknown condition \"{c}\".");
            }
            let sevs = planned
                .get(c.as_str())
                .ok_or_else(|| format!("Record {idx}: \"{c}\" is not in this benchmark's plan."))?;
            if !(1..=BENCH_SEVERITIES as i64).contains(&s) {
                bail!("Record {idx}: \"severity\" must be a whole number from 1 to {BENCH_SEVERITIES}.");
            }
            let s_u8 = s as u8;
            if !sevs.contains(&s_u8) {
                bail!("Record {idx}: \"{c}\" runs at severities {sevs:?}, not {s_u8}.");
            }
            Ok((Some(c), Some(s_u8)))
        }
    }
}

fn validate_record_boxes(
    idx: usize,
    raw: Vec<RawDetection>,
    classes: usize,
    scored: bool,
) -> Result<Vec<BenchDetection>, String> {
    if raw.len() > MAX_BOXES_PER_RECORD {
        bail!("Record {idx}: {} boxes (at most {MAX_BOXES_PER_RECORD} per record).", raw.len());
    }
    raw.into_iter()
        .enumerate()
        .map(|(bi, b)| {
            let bidx = bi + 1;
            if b.class < 0 || (b.class as usize) >= classes {
                bail!("Record {idx}, box {bidx}: class {} is outside 0..={}.", b.class, classes.saturating_sub(1));
            }
            let (x1, y1, x2, y2) = (b.x1 as f32, b.y1 as f32, b.x2 as f32, b.y2 as f32);
            if ![x1, y1, x2, y2].iter().all(|v| v.is_finite()) {
                bail!("Record {idx}, box {bidx}: coordinates must be finite numbers.");
            }
            if x2 < x1 || y2 < y1 {
                bail!("Record {idx}, box {bidx}: x2 ({x2}) or y2 ({y2}) is less than x1 ({x1}) or y1 ({y1}). Boxes use corners (x1, y1, x2, y2), not x, y, width, height.");
            }
            let score = b.score.unwrap_or(1.0) as f32;
            if scored && (!score.is_finite() || !(0.0..=1.0).contains(&score)) {
                bail!("Record {idx}, box {bidx}: score must be between 0 and 1.");
            }
            Ok(BenchDetection { class: b.class as u32, score, x1, y1, x2, y2 })
        })
        .collect()
}

/// Validates parsed prediction records against `bench`, `image_ids`, `catalog_ids`, and `scored`.
pub fn check_predictions(
    parsed: ParsedExternal,
    bench: &Bench,
    image_ids: Option<&[String]>,
    catalog_ids: &[String],
    scored: bool,
) -> Result<CheckedExternal, String> {
    if parsed.records.is_empty() {
        return Err("The file has no prediction records.".into());
    }
    let known: Option<HashSet<&str>> = image_ids.map(|ids| ids.iter().map(String::as_str).collect());
    let planned: HashMap<&str, &[u8]> =
        bench.plan.conditions.iter().map(|c| (c.condition.as_str(), c.severities.as_slice())).collect();
    let (classes, mut total_boxes) = (bench.classes.len(), 0usize);
    let (mut seen, mut clean, mut under, mut out) = (
        HashMap::new(),
        HashSet::new(),
        HashMap::<String, HashMap<u8, HashSet<String>>>::new(),
        Vec::with_capacity(parsed.records.len()),
    );

    for (i, rec) in parsed.records.into_iter().enumerate() {
        let idx = i + 1;
        if rec.image.trim().is_empty() {
            bail!("Record {idx}: \"image\" must be a non-empty image id.");
        }
        if known.as_ref().is_some_and(|k| !k.contains(rec.image.as_str())) {
            bail!("Record {idx}: this benchmark has no image \"{}\".", rec.image);
        }
        let (cond, sev) = validate_record_condition(idx, rec.condition, rec.severity, &planned, catalog_ids)?;
        let boxes = validate_record_boxes(idx, rec.boxes, classes, scored)?;
        let (key, hash) = ((rec.image.clone(), cond.clone(), sev), boxes_digest(&boxes, scored));
        if let Some(&(first, prev_hash)) = seen.get(&key) {
            if prev_hash != hash {
                bail!("Record {idx} repeats record {first} (image \"{}\") with different boxes.", rec.image);
            }
            continue;
        }
        seen.insert(key, (idx, hash));
        total_boxes += boxes.len();
        if let (Some(c), Some(s)) = (&cond, sev) {
            under.entry(c.clone()).or_default().entry(s).or_default().insert(rec.image.clone());
        } else {
            clean.insert(rec.image.clone());
        }
        out.push(BenchPrediction { image: rec.image, condition: cond, severity: sev, boxes });
    }

    let expected: Vec<&str> = match image_ids {
        Some(ids) => ids.iter().map(String::as_str).collect(),
        None => clean.iter().map(String::as_str).collect(),
    };
    if expected.is_empty() {
        return Err(
            "No unchanged-image records found: every image must be answered without a condition.".into()
        );
    }
    let missing_clean: Vec<&str> = expected.iter().copied().filter(|id| !clean.contains(*id)).collect();
    if !missing_clean.is_empty() {
        let more = if missing_clean.len() > 1 {
            format!(" (and {} more)", missing_clean.len() - 1)
        } else {
            String::new()
        };
        bail!(
            "Image \"{}\" has no unchanged record{more}: every image must be answered (with empty \"boxes\" when nothing was found).",
            missing_clean[0]
        );
    }
    for (cond, by_sev) in &under {
        for &s in planned.get(cond.as_str()).copied().unwrap_or(&[]) {
            let got = by_sev.get(&s);
            if let Some(gap) = expected.iter().copied().find(|id| !got.is_some_and(|m| m.contains(*id))) {
                bail!(
                    "Condition \"{cond}\" is incomplete: image \"{gap}\" at severity {s} is missing. Answer every image at every planned severity or leave the condition out."
                );
            }
        }
    }
    let (conditions, missing_conditions) =
        bench.plan.conditions.iter().map(|c| c.condition.clone()).partition(|c| under.contains_key(c));
    let parts_count = if estimate_prediction_bytes(&out) > PART_BYTES {
        parts_of(&out, &bench.plan, PART_BYTES).len()
    } else {
        0
    };
    Ok(CheckedExternal {
        summary: ExternalSummary {
            images: expected.len(),
            conditions,
            missing_conditions,
            boxes: total_boxes,
            has_scores: parsed.has_scores,
            record_count: out.len(),
            parts_count,
        },
        predictions: Arc::new(out),
        checked_scored: scored,
    })
}

fn is_transient(e: &ApiError) -> bool {
    e.code == "server_unreachable" || e.status.is_some_and(|s| s >= 500)
}

/// Uploads validated external predictions in one request or pass-by-pass parts.
#[allow(clippy::too_many_arguments)]
pub fn upload_external_predictions(
    api: &dyn Backend,
    bench_id: &str,
    name: String,
    scored: bool,
    plan: &BenchPlan,
    predictions: &[BenchPrediction],
    max_bytes: usize,
    cancel: &AtomicBool,
) -> ApiResult<BenchEntry> {
    let cancelled = || cancel.load(Ordering::Relaxed);
    let check_cancel =
        || (!cancelled()).then_some(()).ok_or_else(|| ApiError::new("cancelled", "Import cancelled."));
    let start_req = |open, preds| StartBenchEntry {
        contestant: BenchContestantSpec::External { scored, open, predictions: preds },
        name: Some(name.clone()),
        max_images: None,
        conditions: None,
    };
    check_cancel()?;
    if estimate_prediction_bytes(predictions) <= max_bytes {
        let entry = api.start_bench_entry(bench_id, &start_req(false, predictions.to_vec()))?;
        if let Err(e) = check_cancel() {
            let _ = api.delete_bench_entry(bench_id, &entry.id);
            return Err(e);
        }
        return Ok(entry);
    }
    let parts = parts_of(predictions, plan, max_bytes);
    let eid = api.start_bench_entry(bench_id, &start_req(true, Vec::new()))?.id;
    let result: ApiResult<BenchEntry> = (|| {
        for part in parts {
            check_cancel()?;
            let body = BenchPredictions { predictions: part };
            let send = || api.send_bench_predictions(bench_id, &eid, &body).map(|_| ());
            match send() {
                Ok(()) => {}
                Err(e) if !cancelled() && is_transient(&e) => send()?,
                Err(e) => return Err(e),
            }
        }
        check_cancel()?;
        let done = match api.finish_bench_entry(bench_id, &eid) {
            Ok(done) => done,
            Err(e) if !cancelled() && is_transient(&e) => match api.finish_bench_entry(bench_id, &eid) {
                Ok(done) => done,
                Err(e2) if e2.code == "bench_entry_not_open" => {
                    let cur = api.bench_entry(bench_id, &eid)?;
                    if cur.status == BenchEntryStatus::Done { cur } else { return Err(e2) }
                }
                Err(e2) => return Err(e2),
            },
            Err(e) => return Err(e),
        };
        if let Err(e) = check_cancel() {
            let _ = api.delete_bench_entry(bench_id, &eid);
            return Err(e);
        }
        Ok(done)
    })();
    if result.is_err() {
        let _ = api.stop_bench_entry(bench_id, &eid);
        let _ = api.delete_bench_entry(bench_id, &eid);
    }
    result
}

impl FoloApp {
    /// Opens the inline External Predictions import form on `bench_id`'s leaderboard.
    pub fn open_external_entry(&mut self, bench_id: &str, window: &mut Window, cx: &mut Context<Self>) {
        self.bench.form_seq += 1;
        let file_path = cx.new(|cx| TextInput::new("Path to predictions .json or .jsonl", cx));
        let fh = file_path.read(cx).focus_handle(cx);
        self.bench.external = Some(ExternalEntryForm {
            bench: bench_id.to_string(),
            seq: self.bench.form_seq,
            file_path,
            checked_path: None,
            name: cx.new(|cx| TextInput::new("e.g. yolo26n", cx)),
            suggested_name: None,
            scored: true,
            scored_edited: false,
            reading: false,
            file_name: None,
            file_bytes: 0,
            check: None,
            submitting: false,
            cancel: None,
            error: None,
            show_how: false,
        });
        window.focus(&fh);
        cx.notify();
    }

    /// Opens the native file picker for a predictions JSON/JSONL file.
    pub fn pick_external_file(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(seq) = self.bench.external.as_ref().map(|f| f.seq) else { return };
        let handle = window.window_handle();
        let rx = cx.prompt_for_paths(folo_ui::PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some("Choose predictions JSON file".into()),
        });
        cx.spawn(async move |this, cx| {
            if let Some(p) = crate::app::picked_path(&this, rx.await, cx) {
                let _ = handle.update(cx, |_, _, cx| {
                    this.update(cx, |this, cx| {
                        if let Some(f) = this.bench.external.as_ref().filter(|f| f.seq == seq) {
                            let text = p.to_string_lossy().to_string();
                            f.file_path.update(cx, |i, cx| i.set_text(&text, cx));
                            this.load_external_file_path(p, cx);
                        }
                    })
                });
            }
        })
        .detach();
    }

    /// Reads, parses, and validates the predictions file at `path` off the UI thread.
    pub fn load_external_file_path(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        let Some(bid) = self.bench.external.as_ref().filter(|f| !f.submitting).map(|f| f.bench.clone())
        else {
            return;
        };
        let Some(bench) = self.bench_by_id(&bid).cloned() else { return };
        let catalog_ids: Vec<String> = self
            .bench
            .catalog
            .ready()
            .map(|c| c.conditions.iter().map(|x| x.id.clone()).collect())
            .unwrap_or_else(|| bench.plan.conditions.iter().map(|c| c.condition.clone()).collect());
        self.bench.form_seq += 1;
        let seq = self.bench.form_seq;
        let fname = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
        let f = self.bench.external.as_mut().unwrap();
        (f.seq, f.reading, f.checked_path, f.check, f.error, f.file_name) =
            (seq, true, Some(path.to_string_lossy().trim().to_string()), None, None, Some(fname.clone()));
        let (scored, scored_edited) = (f.scored, f.scored_edited);
        cx.notify();
        self.fetch(
            cx,
            move |api| {
                let bytes = std::fs::read(&path).map_err(|e| {
                    ApiError::new("read_failed", format!("Could not read {}: {e}", path.display()))
                })?;
                let len = bytes.len() as u64;
                let text = String::from_utf8(bytes)
                    .map_err(|_| ApiError::new("read_failed", "The predictions file is not valid UTF-8."))?;
                let (mut ids, mut ok_ids, mut off) = (Vec::new(), true, 0u32);
                while (ids.len() as u64) < bench.images {
                    match api.bench_images(&bench.id, off, 1000, None) {
                        Ok(page) if !page.images.is_empty() => {
                            off = off.saturating_add(page.images.len() as u32);
                            ids.extend(page.images.into_iter().map(|im| im.id));
                        }
                        Ok(_) => break,
                        Err(_) => {
                            ok_ids = false;
                            break;
                        }
                    }
                }
                let parsed = match parse_predictions_text(&text) {
                    Ok(p) => p,
                    Err(msg) => return Ok((len, Err(msg))),
                };
                let eff_scored = if scored_edited { scored } else { parsed.has_scores };
                Ok((
                    len,
                    check_predictions(
                        parsed,
                        &bench,
                        ok_ids.then_some(ids.as_slice()),
                        &catalog_ids,
                        eff_scored,
                    ),
                ))
            },
            move |this, r, cx| {
                let Some(f) = this.bench.external.as_mut().filter(|f| f.seq == seq) else { return };
                f.reading = false;
                match r {
                    Ok((len, checked)) => {
                        f.file_bytes = len;
                        if let Ok(ref ok) = checked {
                            if !f.scored_edited {
                                f.scored = ok.summary.has_scores;
                            }
                            let cur = f.name.read(cx).text().trim().to_string();
                            if (cur.is_empty() || f.suggested_name.as_deref() == Some(cur.as_str()))
                                && !fname.is_empty()
                            {
                                let suggested = suggest_external_name(&fname);
                                f.name.update(cx, |i, cx| i.set_text(&suggested, cx));
                                f.suggested_name = Some(suggested);
                            }
                        }
                        f.check = Some(checked);
                    }
                    Err(e) => f.check = Some(Err(e.message)),
                }
            },
        );
    }

    /// Reads the currently typed file path in the External Predictions form and validates it.
    pub fn check_typed_external_file(&mut self, cx: &mut Context<Self>) {
        let Some(path) = self.bench.external.as_ref().map(|f| f.file_path.read(cx).text().trim().to_string())
        else {
            return;
        };
        if path.is_empty() {
            if let Some(f) = self.bench.external.as_mut() {
                (f.checked_path, f.check) =
                    (None, Some(Err("Choose or paste a path to a predictions JSON/JSONL file.".into())));
            }
            return cx.notify();
        }
        self.load_external_file_path(PathBuf::from(path), cx);
    }

    /// Updates whether the external entry uses confidences, re-validating when enabling on a checked file.
    pub fn set_external_scored(&mut self, scored: bool, cx: &mut Context<Self>) {
        let should_recheck = {
            let Some(f) = self.bench.external.as_mut().filter(|f| !f.submitting) else { return };
            let was_scored = std::mem::replace(&mut f.scored, scored);
            (f.scored_edited, f.error) = (true, None);
            let cur = f.file_path.read(cx).text().trim().to_string();
            if scored
                && !was_scored
                && !cur.is_empty()
                && f.checked_path.as_deref().map(str::trim) == Some(cur.as_str())
            {
                true
            } else {
                if scored
                    && let Some(Ok(c)) = f.check.as_ref()
                    && let Err(msg) = validate_box_scores(&c.predictions)
                {
                    f.error = Some(ApiError::new("invalid_body", msg));
                }
                false
            }
        };
        if should_recheck { self.check_typed_external_file(cx) } else { cx.notify() }
    }

    /// Submits the validated External Predictions entry to `/api/bench`.
    pub fn submit_external_entry(&mut self, cx: &mut Context<Self>) {
        let Some(f) = self.bench.external.as_mut().filter(|f| !f.submitting && !f.reading) else { return };
        let validated = (|| -> Result<(String, Arc<Vec<BenchPrediction>>), String> {
            let cur = f.file_path.read(cx).text().trim().to_string();
            if f.checked_path.as_deref().map(str::trim) != Some(cur.as_str()) {
                return Err("The file path changed — click Check file before scoring.".into());
            }
            let name = f.name.read(cx).text().trim().to_string();
            if name.is_empty() {
                return Err("Enter a name for the leaderboard.".into());
            }
            if name.chars().count() > BENCH_NAME_MAX {
                bail!("Name must be at most {BENCH_NAME_MAX} characters.");
            }
            let Some(Ok(checked)) = f.check.as_ref() else {
                return Err("Choose and validate a predictions file first.".into());
            };
            if f.scored && !checked.checked_scored {
                return Err(
                    "Confidences were enabled after checking — click Check file to re-validate.".into()
                );
            }
            if f.scored {
                validate_box_scores(&checked.predictions)?;
            }
            Ok((name, checked.predictions.clone()))
        })();
        let (name, preds) = match validated {
            Ok(v) => v,
            Err(msg) => {
                f.error = Some(ApiError::new("invalid_body", msg));
                return cx.notify();
            }
        };
        let (bid, seq, scored) = (f.bench.clone(), f.seq, f.scored);
        let Some(plan) = self.bench_by_id(&bid).map(|b| b.plan.clone()) else { return };
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_bg = cancel.clone();
        let f = self.bench.external.as_mut().unwrap();
        (f.submitting, f.cancel, f.error) = (true, Some(cancel), None);
        let (since, bid_req) = (self.bench.ev_seq, bid.clone());
        self.fetch(
            cx,
            move |api| {
                upload_external_predictions(
                    api, &bid_req, name, scored, &plan, &preds, PART_BYTES, &cancel_bg,
                )
            },
            move |this, r, cx| {
                let Some(f) = this.bench.external.as_mut().filter(|f| f.seq == seq) else { return };
                (f.submitting, f.cancel) = (false, None);
                match r {
                    Ok(entry) => {
                        if entry.status == BenchEntryStatus::Done {
                            let (label, detail) = (
                                entry.name.clone(),
                                entry.score.as_ref().map(|s| format!("Score {:.1}", s.total).into()),
                            );
                            this.bench.external = None;
                            this.toast(Tone::Success, format!("{label} scored"), detail, cx);
                        } else {
                            let msg = entry.error.clone().unwrap_or_else(|| {
                                format!(
                                    "Entry ended with status {} instead of scoring.",
                                    entry.status.label()
                                )
                            });
                            let mut err = ApiError::new("bench_entry_failed", msg);
                            if let Some(hint) = entry.hint.clone() {
                                err = err.with_hint(hint);
                            }
                            f.error = Some(err);
                        }
                        this.apply_entry(&bid, entry, since);
                        this.load_bench_entries(&bid, cx);
                        this.refresh_benches(cx);
                    }
                    Err(e) => f.error = Some(e),
                }
            },
        );
        cx.notify();
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;

    use super::*;
    use crate::api::mock::MockBackend;
    use crate::app::test_helpers::delegate_backend_core;

    struct CancelDuringFinishBackend {
        inner: MockBackend,
        cancel: Arc<AtomicBool>,
        delete_calls: Arc<AtomicUsize>,
    }

    impl Backend for CancelDuringFinishBackend {
        delegate_backend_core!();
        fn health(&self) -> ApiResult<Health> {
            self.inner.health()
        }
        fn system(&self) -> ApiResult<SystemResponse> {
            self.inner.system()
        }
        fn export_model(&self, id: &str, fmt: &str) -> ApiResult<ExportResult> {
            self.inner.export_model(id, fmt)
        }
        fn start_bench_entry(&self, id: &str, req: &StartBenchEntry) -> ApiResult<BenchEntry> {
            self.inner.start_bench_entry(id, req)
        }
        fn send_bench_predictions(
            &self,
            id: &str,
            entry_id: &str,
            req: &BenchPredictions,
        ) -> ApiResult<BenchEntry> {
            self.inner.send_bench_predictions(id, entry_id, req)
        }
        fn finish_bench_entry(&self, id: &str, entry_id: &str) -> ApiResult<BenchEntry> {
            let done = self.inner.finish_bench_entry(id, entry_id)?;
            self.cancel.store(true, Ordering::Relaxed);
            Ok(done)
        }
        fn stop_bench_entry(&self, id: &str, entry_id: &str) -> ApiResult<BenchEntry> {
            self.inner.stop_bench_entry(id, entry_id)
        }
        fn delete_bench_entry(&self, id: &str, entry_id: &str) -> ApiResult<()> {
            if self.delete_calls.fetch_add(1, Ordering::Relaxed) == 0 {
                return Err(ApiError {
                    status: Some(503),
                    ..ApiError::new("server_unreachable", "Transient delete failure")
                });
            }
            self.inner.delete_bench_entry(id, entry_id)
        }
    }

    #[test]
    fn multipart_cancel_during_finish_retries_delete_on_transient_failure() {
        let cancel = Arc::new(AtomicBool::new(false));
        let delete_calls = Arc::new(AtomicUsize::new(0));
        let backend = CancelDuringFinishBackend {
            inner: MockBackend::new(4200, true),
            cancel: cancel.clone(),
            delete_calls: delete_calls.clone(),
        };
        let bench = backend.inner.benches().unwrap().into_iter().find(|b| b.id == "bn_7a04").unwrap();
        let imgs = backend.inner.bench_images(&bench.id, 0, 1000, None).unwrap().images;
        let preds: Vec<_> = imgs
            .iter()
            .map(|im| BenchPrediction {
                image: im.id.clone(),
                condition: None,
                severity: None,
                boxes: vec![BenchDetection { class: 0, score: 0.85, x1: 8.0, y1: 8.0, x2: 32.0, y2: 32.0 }],
            })
            .collect();
        assert!(parts_of(&preds, &bench.plan, 256).len() > 1);

        let err = upload_external_predictions(
            &backend,
            &bench.id,
            "cancel-during-finish".into(),
            true,
            &bench.plan,
            &preds,
            256,
            &cancel,
        )
        .unwrap_err();
        assert_eq!(err.code, "cancelled");
        assert_eq!(delete_calls.load(Ordering::Relaxed), 2);
        assert!(
            backend.inner.bench_entries(&bench.id).unwrap().iter().all(|e| e.name != "cancel-during-finish")
        );
    }
}
