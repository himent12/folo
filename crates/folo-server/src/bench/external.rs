//! External entries: single-request or multipart ([`Filling`]) predictions validated atomically per part,
//! deduplicated on identical retries, graded pass-by-pass to bound memory ([`MAX_HELD_BOXES`]), and expired on idle.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use folo_api::{
    BenchContestant, BenchDetection, BenchEntry, BenchEntryStatus, BenchEvent, BenchPrediction, BenchProgress,
};
use folo_bench::score::{self, Map, Sample};
use folo_bench::{Condition, conditions};

use super::entries::{check_entry_id_free, new_entry};
use super::model::{self, write_closed};
use super::results;
use super::state::{BenchFile, Slot, lock};
use super::{add_entry, invalid, status_name};
use crate::error::{Error, Result};
use crate::util::{rfc3339, unix_now};

/// Most boxes one record carries.
pub const MAX_BOXES: usize = 1000;
/// Hint attached when a multipart upload repeats an already-received record with different boxes.
pub const RETRY_PART_HINT: &str = "send only the records not sent yet; this part was not taken";
/// Most boxes an open entry holds in memory at once.
pub const MAX_HELD_BOXES: u64 = 20_000_000;
/// Idle timeout for open external entries.
pub const OPEN_TIMEOUT: Duration = Duration::from_secs(30 * 60);

fn record(i: usize, p: &BenchPrediction) -> String {
    match (&p.condition, p.severity) {
        (Some(c), Some(s)) => format!("prediction {} (image '{}', {c} {s})", i + 1, p.image),
        (Some(c), None) => format!("prediction {} (image '{}', {c})", i + 1, p.image),
        _ => format!("prediction {} (image '{}', unchanged)", i + 1, p.image),
    }
}

fn content(p: &BenchPrediction, scored: bool) -> u64 {
    let bits = |v: f32| if v == 0.0 { 0.0f32.to_bits() } else { v.to_bits() } as u64;
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    let mut eat = |v: u64| {
        for b in v.to_le_bytes() {
            h = (h ^ b as u64).wrapping_mul(0x0100_0000_01B3);
        }
    };
    eat(p.boxes.len() as u64);
    for d in &p.boxes {
        eat(d.class as u64);
        eat(if scored { bits(d.score) } else { 0 });
        for v in [d.x1, d.y1, d.x2, d.y2] {
            eat(bits(v));
        }
    }
    h
}

struct PassFill {
    seen: Vec<Option<u64>>,
    boxes: Vec<Vec<BenchDetection>>,
    count: usize,
    map: Option<Map>,
}

struct Finished {
    clean: Vec<Sample>,
    runs: Vec<(Condition, u8, Map)>,
    complete: bool,
}

/// An external entry collecting prediction parts in memory (`passes[0]` = unchanged, `passes[1..]` = `variants`).
pub struct Filling {
    file: BenchFile,
    scored: bool,
    variants: Vec<(Condition, u8)>,
    index: HashMap<String, usize>,
    passes: Vec<PassFill>,
    pub received: u64,
    held: u64,
    max_held: u64,
    pub closed: bool,
    pub last_event: Option<Instant>,
    pub last_part: Instant,
}

impl Filling {
    fn new(file: BenchFile, scored: bool) -> Self {
        let (variants, n) = (folo_bench::variants(&file.plan), file.images.len());
        let index = file.images.iter().enumerate().map(|(i, im)| (im.id.clone(), i)).collect();
        let passes = (0..=variants.len())
            .map(|_| PassFill { seen: vec![None; n], boxes: vec![Vec::new(); n], count: 0, map: None })
            .collect();
        Self {
            passes,
            variants,
            index,
            file,
            scored,
            received: 0,
            held: 0,
            max_held: MAX_HELD_BOXES,
            closed: false,
            last_event: None,
            last_part: Instant::now(),
        }
    }

    fn resolve_pass(&self, what: &str, p: &BenchPrediction) -> Result<usize> {
        let (c, s) = match (&p.condition, p.severity) {
            (None, None) => return Ok(0),
            (None, Some(_)) => return Err(invalid(format!("{what}: a severity needs its condition"))),
            (Some(c), None) => return Err(invalid(format!("{what}: condition '{c}' needs its severity"))),
            (Some(c), Some(s)) => (c, s),
        };
        let cond = Condition::parse(c).ok_or_else(|| {
            invalid(format!("{what}: '{c}' is not a condition of the catalog"))
                .hint("GET /api/bench/catalog lists the conditions")
        })?;
        self.variants.iter().position(|&(vc, vs)| vc == cond && vs == s).map(|v| v + 1).ok_or_else(|| {
            let pcs = &self.file.plan.conditions;
            let runs = if pcs.is_empty() {
                "the unchanged images only".into()
            } else {
                pcs.iter()
                    .map(|pc| format!("{} {:?}", pc.condition, pc.severities))
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            invalid(format!("{what}: the benchmark's plan does not run {c} at severity {s} (it runs {runs})"))
        })
    }

    fn validate_boxes(&self, what: &str, boxes: &[BenchDetection]) -> Result<()> {
        let classes = self.file.classes.len();
        if boxes.len() > MAX_BOXES {
            let msg = format!("{what} has {} boxes; a record carries at most {MAX_BOXES}", boxes.len());
            return Err(invalid(msg));
        }
        for (b, d) in boxes.iter().enumerate() {
            let n = b + 1;
            if d.class as usize >= classes {
                let last = classes.saturating_sub(1);
                let msg = format!(
                    "{what}, box {n}: class {} is not one of the benchmark's {classes} classes (0 to {last})",
                    d.class
                );
                return Err(invalid(msg));
            }
            if ![d.x1, d.y1, d.x2, d.y2].iter().all(|v| v.is_finite()) {
                return Err(invalid(format!("{what}, box {n}: a coordinate is not a finite number")));
            }
            if d.x2 < d.x1 || d.y2 < d.y1 {
                let msg = format!(
                    "{what}, box {n}: x2 {} or y2 {} is less than x1 {} or y1 {}",
                    d.x2, d.y2, d.x1, d.y1
                );
                let hint = "a box is its corners in pixels: top-left (x1, y1), bottom-right (x2, y2), not x, y, width, height";
                return Err(invalid(msg).hint(hint));
            }
            if self.scored && !(0.0..=1.0).contains(&d.score) {
                return Err(invalid(format!("{what}, box {n}: score {} is outside 0..=1", d.score)));
            }
        }
        Ok(())
    }

    fn add(&mut self, predictions: Vec<BenchPrediction>) -> Result<()> {
        let mut targets = Vec::with_capacity(predictions.len());
        let mut here: HashMap<(usize, usize), (usize, u64)> = HashMap::new();
        let mut new_boxes = 0u64;
        for (i, p) in predictions.iter().enumerate() {
            let what = record(i, p);
            let Some(&image) = self.index.get(p.image.as_str()) else {
                let msg = format!("{what}: the benchmark has no image '{}'", p.image);
                return Err(invalid(msg).hint("GET /api/bench/benchmarks/{id}/images lists its image ids"));
            };
            let pass = self.resolve_pass(&what, p)?;
            let hash = content(p, self.scored);
            if let Some(&(first, h)) = here.get(&(pass, image)) {
                if h != hash {
                    let msg = format!(
                        "{what} repeats prediction {} with other boxes: answer each image and condition once",
                        first + 1
                    );
                    return Err(invalid(msg));
                }
                targets.push(None);
                continue;
            }
            here.insert((pass, image), (i, hash));
            match self.passes[pass].seen[image] {
                Some(h) if h == hash => {
                    targets.push(None);
                    continue;
                }
                Some(_) => {
                    let msg = format!(
                        "{what} was received in an earlier part with other boxes: answer each image and condition once"
                    );
                    return Err(invalid(msg).hint(RETRY_PART_HINT));
                }
                None => {}
            }
            self.validate_boxes(&what, &p.boxes)?;
            new_boxes += p.boxes.len() as u64;
            targets.push(Some((pass, image, hash)));
        }
        if self.held + new_boxes > self.max_held {
            let msg = format!(
                "this part would make the entry hold {} boxes in memory, more than its {}: send it pass by pass \
                 (the unchanged images, then each condition and severity), so each condition's severity is graded \
                 and let go of as soon as all its images are in",
                self.held + new_boxes,
                self.max_held
            );
            return Err(invalid(msg));
        }
        let mut touched = HashSet::new();
        for (p, target) in predictions.into_iter().zip(targets) {
            let Some((pass, image, hash)) = target else { continue };
            if pass > 0 {
                touched.insert(pass);
            }
            let fill = &mut self.passes[pass];
            fill.seen[image] = Some(hash);
            self.held += p.boxes.len() as u64;
            fill.boxes[image] = p.boxes;
            fill.count += 1;
            self.received += 1;
        }
        for pass in touched {
            if self.passes[pass].count == self.file.images.len() && self.passes[pass].map.is_none() {
                self.grade_variant(pass);
            }
        }
        self.last_part = Instant::now();
        Ok(())
    }

    fn grade_variant(&mut self, pass: usize) {
        let (c, s) = self.variants[pass - 1];
        let boxes = std::mem::take(&mut self.passes[pass].boxes);
        self.held -= boxes.iter().map(|b| b.len() as u64).sum::<u64>();
        let samples: Vec<Sample> = boxes
            .into_iter()
            .zip(&self.file.images)
            .map(|(detections, im)| Sample {
                truths: conditions::moved_boxes(c, s, im.width, im.height, &im.boxes).expect("valid"),
                detections,
            })
            .collect();
        self.passes[pass].map = Some(score::map(&samples, self.file.classes.len(), self.scored));
    }

    fn finish(&mut self) -> Result<Finished> {
        if let Some(m) = self.passes[0].seen.iter().position(Option::is_none) {
            let msg = format!(
                "no prediction for image '{}' (unchanged): every image of the benchmark must be answered for, an \
                 image with nothing found with an empty boxes list",
                self.file.images[m].id
            );
            return Err(invalid(msg));
        }
        let (mut complete, mut runs) = (true, Vec::new());
        for pc in &self.file.plan.conditions {
            let Some(cond) = Condition::parse(&pc.condition) else { continue };
            let of: Vec<usize> =
                self.variants.iter().enumerate().filter(|(_, v)| v.0 == cond).map(|(i, _)| i + 1).collect();
            if !of.iter().any(|&p| self.passes[p].count > 0) {
                complete = false;
                continue;
            }
            for &p in &of {
                if let Some(m) = self.passes[p].seen.iter().position(Option::is_none) {
                    let msg = format!(
                        "condition '{}' is answered, but not for image '{}' at severity {}: answer a condition \
                         for every image at every planned severity ({:?}), or leave it out",
                        pc.condition,
                        self.file.images[m].id,
                        self.variants[p - 1].1,
                        pc.severities
                    );
                    return Err(invalid(msg));
                }
                let (c, s) = self.variants[p - 1];
                runs.push((c, s, self.passes[p].map.expect("a whole variant is graded")));
            }
        }
        let boxes = std::mem::take(&mut self.passes[0].boxes);
        self.held = 0;
        let clean = boxes
            .into_iter()
            .zip(&self.file.images)
            .map(|(detections, im)| Sample { truths: im.boxes.clone(), detections })
            .collect();
        self.closed = true;
        Ok(Finished { clean, runs, complete })
    }
}

pub(super) fn start(
    slot: &Slot,
    name: String,
    scored: bool,
    open: bool,
    predictions: Vec<BenchPrediction>,
    requested_id: Option<String>,
) -> Result<BenchEntry> {
    let (file, fingerprint) = {
        let st = slot.live()?;
        if let Some(ref eid) = requested_id {
            check_entry_id_free(&st, eid)?;
        }
        (st.file.clone(), st.fingerprint.clone())
    };
    let mut fill = Filling::new(file.clone(), scored);
    fill.add(predictions)?;
    let done_data = if open {
        fill.last_event = Some(Instant::now());
        None
    } else {
        let f = fill.finish()?;
        let g = results::grade_file(&file, file.images.len(), scored, f.complete, &f.clean, &f.runs);
        Some((f, g))
    };
    let mut state = slot.live()?;
    if state.fingerprint != fingerprint {
        let msg = "the benchmark's plan changed while the entry was checked";
        return Err(Error::conflict("bench_frozen", msg).hint("send the request again"));
    }
    let cap = (file.images.len() * fill.passes.len()) as u64;
    let (status, total) = if open { (BenchEntryStatus::Running, cap) } else { (BenchEntryStatus::Done, 0) };
    let mut entry =
        new_entry(&state, requested_id, name, BenchContestant::External, status, file.images.len(), total)?;
    entry.scored = scored;
    let (parts, open_fill) = match &done_data {
        None => {
            entry.progress.done = fill.received;
            (None, Some(Arc::new(Mutex::new(fill))))
        }
        Some((finished, graded)) => {
            entry.finished = Some(entry.created.clone());
            apply_done(&mut entry, finished, graded, fill.received);
            (Some((&graded.parts, graded.images.as_slice())), None)
        }
    };
    add_entry(slot, &mut state, entry.clone(), Arc::new(AtomicBool::new(false)), parts, open_fill)?;
    Ok(entry)
}

fn with_open<T>(
    slot: &Slot,
    entry_id: &str,
    op: impl FnOnce(&mut Filling) -> Result<T>,
) -> Result<(Arc<Mutex<Filling>>, T)> {
    let fill = {
        let st = slot.live()?;
        let e = st.entry(entry_id)?;
        e.open.clone().ok_or_else(|| not_open(entry_id, &e.entry))?
    };
    let out = {
        let mut f = lock(&fill);
        if f.closed { None } else { Some(op(&mut f)?) }
    };
    match out {
        Some(v) => Ok((fill, v)),
        None => Err(not_open(entry_id, &slot.live()?.entry(entry_id)?.entry)),
    }
}

pub(super) fn add(slot: &Slot, entry_id: &str, predictions: Vec<BenchPrediction>) -> Result<BenchEntry> {
    let (fill, (received, emit)) = with_open(slot, entry_id, |f| {
        f.add(predictions)?;
        let emit = f.last_event.is_none_or(|t| t.elapsed() >= model::PROGRESS_EVERY);
        if emit {
            f.last_event = Some(Instant::now());
        }
        Ok((f.received, emit))
    })?;
    commit_add(slot, entry_id, &fill, received, emit)
}

fn commit_add(
    slot: &Slot,
    entry_id: &str,
    fill: &Arc<Mutex<Filling>>,
    received: u64,
    emit: bool,
) -> Result<BenchEntry> {
    let mut state = slot.live()?;
    let e = state.entry_mut(entry_id).ok_or_else(|| super::state::entry_not_found(&slot.id, entry_id))?;
    if e.open.as_ref().is_none_or(|o| !Arc::ptr_eq(o, fill)) {
        return if e.entry.status == BenchEntryStatus::Done {
            Ok(e.entry.clone())
        } else {
            Err(not_open(entry_id, &e.entry))
        };
    }
    e.entry.progress.done = e.entry.progress.done.max(received);
    let entry = e.entry.clone();
    if emit {
        slot.emit(BenchEvent::Entry(Box::new(entry.clone())));
    }
    Ok(entry)
}

pub(super) fn finish(slot: &Slot, entry_id: &str) -> Result<BenchEntry> {
    let (fill, (finished, scored, received, file)) =
        with_open(slot, entry_id, |f| Ok((f.finish()?, f.scored, f.received, f.file.clone())))?;
    let graded = results::grade_file(
        &file,
        file.images.len(),
        scored,
        finished.complete,
        &finished.clean,
        &finished.runs,
    );
    let mut state = slot.live()?;
    let e = state.entry(entry_id)?;
    if e.open.as_ref().is_none_or(|o| !Arc::ptr_eq(o, &fill)) {
        return Err(not_open(entry_id, &e.entry));
    }
    let mut entry = e.entry.clone();
    (entry.status, entry.finished) = (BenchEntryStatus::Done, Some(rfc3339(unix_now())));
    apply_done(&mut entry, &finished, &graded, received);
    let entry = write_closed(slot, &state, entry, Some((&graded.parts, &graded.images)));
    let e = state.entry_mut(entry_id).expect("looked up above");
    (e.open, e.entry) = (None, entry.clone());
    slot.emit(BenchEvent::Entry(Box::new(entry.clone())));
    slot.emit_bench(&state);
    Ok(entry)
}

fn span(d: Duration) -> String {
    match d.as_secs() {
        s if s >= 120 => format!("{} minutes", s / 60),
        s if s >= 2 => format!("{s} seconds"),
        _ => format!("{} ms", d.as_millis()),
    }
}

pub(super) fn expire(slot: &Slot, timeout: Duration, now: Instant) {
    let mut state = slot.lock();
    if state.deleted {
        return;
    }
    let mut any = false;
    for i in 0..state.entries.len() {
        let stale = state.entries[i].open.as_ref().is_some_and(|o| {
            let mut f = lock(o);
            let expired = !f.closed && now.saturating_duration_since(f.last_part) >= timeout;
            if expired {
                f.closed = true;
            }
            expired
        });
        if !stale {
            continue;
        }
        state.entries[i].open = None;
        let mut entry = state.entries[i].entry.clone();
        (entry.status, entry.finished) = (BenchEntryStatus::Failed, Some(rfc3339(unix_now())));
        entry.error = Some(format!("no predictions arrived for {}", span(timeout)));
        entry.hint = Some("start it again (POST /api/bench/benchmarks/{id}/entries with contestant.open: true) and send its parts without long pauses".into());
        let entry = write_closed(slot, &state, entry, None);
        state.entries[i].entry = entry.clone();
        slot.emit(BenchEvent::Entry(Box::new(entry)));
        any = true;
    }
    if any {
        slot.emit_bench(&state);
    }
}

pub(super) fn not_open(id: &str, entry: &BenchEntry) -> Error {
    let what = match (&entry.contestant, entry.status) {
        (BenchContestant::External, BenchEntryStatus::Running) => "being finished".into(),
        (BenchContestant::External, s) => format!("an external entry that is {}", status_name(s)),
        (BenchContestant::Model { .. }, _) => "a model entry".into(),
        (BenchContestant::Agent { .. }, _) => "an agent entry".into(),
    };
    let msg = format!("entry '{id}' is not an open external entry: it is {what}");
    Error::conflict("bench_entry_not_open", msg).hint(
        "POST /api/bench/benchmarks/{id}/entries with contestant.open: true starts one to fill in parts",
    )
}

fn apply_done(entry: &mut BenchEntry, finished: &Finished, graded: &results::Graded, received: u64) {
    entry.conditions = !finished.runs.is_empty();
    entry.progress = BenchProgress { done: received, total: received, ..Default::default() };
    graded.apply_to(entry);
}

#[cfg(test)]
mod tests {
    use axum::http::StatusCode;
    use folo_api::{BBox, BenchPlan};

    use super::super::state::test_util::{bench_entry, bench_file, image_rec, plan_cond};
    use super::*;

    fn file() -> BenchFile {
        let bx = vec![BBox { class: 0, x1: 10.0, y1: 10.0, x2: 50.0, y2: 50.0 }];
        let conds = vec![plan_cond("haze", &[1, 3]), plan_cond("distance", &[2])];
        let imgs = vec![image_rec("1", 100, bx.clone()), image_rec("2", 100, bx)];
        BenchFile {
            plan: BenchPlan { conditions: conds, ..BenchPlan::default() },
            ..bench_file("bn_1", &["a", "b"], imgs)
        }
    }

    fn p(image: &str) -> BenchPrediction {
        let d = BenchDetection { class: 0, score: 0.5, x1: 10.0, y1: 10.0, x2: 50.0, y2: 50.0 };
        BenchPrediction { image: image.into(), condition: None, severity: None, boxes: vec![d] }
    }

    fn pv(image: &str, c: &str, s: u8) -> BenchPrediction {
        BenchPrediction { condition: Some(c.into()), severity: Some(s), ..p(image) }
    }

    fn all() -> Vec<BenchPrediction> {
        let mut v = vec![p("2"), p("1")];
        for im in ["1", "2"] {
            v.extend([pv(im, "haze", 1), pv(im, "haze", 3), pv(im, "distance", 2)]);
        }
        v
    }

    fn check(f: &BenchFile, scored: bool, preds: &[BenchPrediction]) -> Result<Finished> {
        let mut fill = Filling::new(f.clone(), scored);
        fill.add(preds.to_vec())?;
        fill.finish()
    }

    #[test]
    fn complete_partial_and_moved_truth() {
        let f = file();
        let c = check(&f, true, &all()).unwrap();
        let ran: Vec<_> = c.runs.iter().map(|r| (r.0.id(), r.1)).collect();
        assert!(c.complete && c.clean.len() == 2 && ran == [("haze", 1), ("haze", 3), ("distance", 2)]);
        assert_eq!((c.runs[0].2.map50, c.runs[2].2.map50), (1.0, 0.0));
        let clean = check(&f, true, &all()[..2]).unwrap();
        assert!(!clean.complete && clean.runs.is_empty());
    }

    #[test]
    fn parts_in_any_order_come_to_what_one_request_does() {
        let f = file();
        let whole = check(&f, true, &all()).unwrap();
        let (mut fill, mut recs) = (Filling::new(f, true), all());
        recs.reverse();
        recs.chunks(2).for_each(|part| fill.add(part.to_vec()).unwrap());
        assert!(fill.passes[1..].iter().all(|v| v.map.is_some() && v.boxes.is_empty()) && fill.received == 8);
        let parts = fill.finish().unwrap();
        assert_eq!((parts.clean, parts.runs, fill.closed), (whole.clean, whole.runs, true));
    }

    #[test]
    fn a_part_is_all_or_nothing_and_repeats_are_refused_across_parts() {
        let f = file();
        let mut fill = Filling::new(f.clone(), true);
        fill.add(vec![p("1")]).unwrap();
        assert!(fill.add(vec![p("2"), p("9")]).unwrap_err().body.message.contains("no image '9'"));
        fill.add(vec![p("1")]).unwrap();
        assert_eq!(fill.received, 1);

        let det = BenchDetection { class: 0, score: -0.0, x1: -0.0, y1: 0.0, x2: 10.0, y2: 10.0 };
        let mut nz = BenchPrediction { boxes: vec![det], ..p("2") };
        let mut fz = Filling::new(f.clone(), true);
        fz.add(vec![nz.clone()]).unwrap();
        (nz.boxes[0].score, nz.boxes[0].x1) = (0.0, 0.0);
        fz.add(vec![nz]).unwrap();
        assert_eq!(fz.received, 1);

        let mut other = p("1");
        other.boxes[0].x2 = 51.0;
        let msg = fill.add(vec![other]).unwrap_err().body.message;
        assert!(msg.contains("was received in an earlier part with other boxes"));

        let mut rescored = p("1");
        rescored.boxes[0].score = 0.7;
        assert!(fill.add(vec![rescored.clone()]).is_err());
        let mut unscored = Filling::new(f, false);
        unscored.add(vec![p("1")]).unwrap();
        unscored.add(vec![rescored]).unwrap();
        assert_eq!(unscored.received, 1);

        let err = fill.finish().err().unwrap().body.message;
        assert!(err.contains("no prediction for image '2'") && !fill.closed);
        fill.add(vec![p("2")]).unwrap();
        assert!(!fill.finish().unwrap().complete);
    }

    #[test]
    fn identical_repeats_in_one_part_count_once_and_what_is_held_is_capped() {
        let mut fill = Filling::new(file(), true);
        fill.add(vec![p("1"), p("1")]).unwrap();
        assert_eq!((fill.received, fill.held), (1, 1));
        fill.max_held = 4;
        fill.add(vec![pv("1", "haze", 1), pv("2", "haze", 1)]).unwrap();
        assert_eq!(fill.held, 1);
        let e = fill.add(vec![BenchPrediction { boxes: vec![p("2").boxes[0]; 4], ..p("2") }]).unwrap_err();
        assert!(e.body.message.contains("would make the entry hold 5 boxes in memory, more than its 4"));
        assert!(e.body.message.contains("pass by pass") && fill.received == 3);
    }

    #[test]
    fn every_wrong_record_is_named() {
        let (f, base) = (file(), vec![p("1"), p("2")]);
        let mb = |i: usize, ed: fn(&mut BenchPrediction)| {
            let mut v = base.clone();
            ed(&mut v[i]);
            v
        };
        let empty = BenchPrediction { boxes: vec![], ..p("1") };
        let sev_only = BenchPrediction { severity: Some(1), ..p("1") };
        let cond_only = BenchPrediction { severity: None, ..pv("1", "haze", 1) };
        let partial_haze =
            [base.clone(), vec![pv("1", "haze", 1), pv("2", "haze", 1), pv("1", "haze", 3)]].concat();
        let cases: Vec<(Vec<BenchPrediction>, &str)> = vec![
            (vec![p("1"), p("9")], "prediction 2 (image '9', unchanged): the benchmark has no image '9'"),
            (vec![pv("1", "fog", 1)], "'fog' is not a condition of the catalog"),
            (vec![pv("1", "jpeg", 1)], "the benchmark's plan does not run jpeg at severity 1"),
            (vec![pv("1", "haze", 2)], "does not run haze at severity 2"),
            (
                vec![p("1"), empty],
                "prediction 2 (image '1', unchanged) repeats prediction 1 with other boxes",
            ),
            (vec![sev_only], "a severity needs its condition"),
            (vec![cond_only], "condition 'haze' needs its severity"),
            (vec![p("1")], "no prediction for image '2' (unchanged)"),
            (partial_haze, "condition 'haze' is answered, but not for image '2' at severity 3"),
            (mb(1, |r| r.boxes[0].class = 2), "prediction 2 (image '2', unchanged), box 1: class 2"),
            (mb(0, |r| r.boxes[0].score = 1.5), "score 1.5"),
            (
                mb(1, |r| r.boxes[0].x2 = 5.0),
                "prediction 2 (image '2', unchanged), box 1: x2 5 or y2 50 is less than x1 10",
            ),
            (mb(0, |r| r.boxes[0].y1 = 60.0), "is less than"),
            (mb(0, |r| r.boxes[0].x2 = f32::INFINITY), "not a finite number"),
            (
                mb(0, |r| r.boxes = vec![r.boxes[0]; MAX_BOXES + 1]),
                "has 1001 boxes; a record carries at most 1000",
            ),
        ];
        for (preds, want) in cases {
            let e = check(&f, true, &preds).err().expect(want);
            assert!(
                e.body.code == "invalid_body" && e.body.message.contains(want),
                "{} / {want}",
                e.body.message
            );
        }
        let hint = check(&f, true, &mb(1, |r| r.boxes[0].x2 = 5.0)).err().unwrap().body.hint.unwrap();
        assert!(hint.contains("not x, y, width, height"));
        assert!(check(&f, false, &mb(0, |r| r.boxes[0].score = 1.5)).is_ok());
        assert!(check(&f, true, &mb(0, |r| r.boxes[0].x2 = r.boxes[0].x1)).is_ok());
        assert!(check(&f, true, &mb(0, |r| r.boxes = vec![r.boxes[0]; MAX_BOXES])).is_ok());
    }

    #[test]
    fn commit_add_rejects_closed_entry_without_mutating_or_emitting_sse() {
        let dir = folo_test_support::TestDir::new("bench-external-commit-add-closed");
        let f = file();
        let fill = Arc::new(Mutex::new(Filling::new(f.clone(), true)));
        let mut entry = bench_entry("be_closed", BenchEntryStatus::Stopped, None);
        entry.progress.done = 1;
        let es =
            super::super::state::EntryState { entry, cancel: Arc::new(AtomicBool::new(true)), open: None };
        let st = super::super::state::State {
            file: f,
            fingerprint: "fp".into(),
            entries: vec![es],
            loops: vec![],
            deleted: false,
        };
        let slot = Slot::new(dir.to_path_buf(), st);
        let mut rx = slot.subscribe();
        let err = commit_add(&slot, "be_closed", &fill, 5, true).unwrap_err();
        assert_eq!((err.status, err.body.code.as_str()), (StatusCode::CONFLICT, "bench_entry_not_open"));
        assert!(
            slot.live().unwrap().entry("be_closed").unwrap().entry.progress.done == 1
                && rx.try_recv().is_err()
        );

        {
            let mut st = slot.live().unwrap();
            let e = st.entry_mut("be_closed").unwrap();
            (e.entry.status, e.entry.progress.done) = (BenchEntryStatus::Done, 2);
        }
        let done = commit_add(&slot, "be_closed", &fill, 5, true).unwrap();
        assert_eq!((done.status, done.progress.done), (BenchEntryStatus::Done, 2));
        assert!(
            slot.live().unwrap().entry("be_closed").unwrap().entry.progress.done == 2
                && rx.try_recv().is_err()
        );
    }
}
