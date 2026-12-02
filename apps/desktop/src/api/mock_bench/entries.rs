//! Benchmark entries, self-improvement loops, live progression, and SSE event streams.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::sync::mpsc::channel;
use std::time::Duration;

use crate::api::mock::{DatasetFixture, ensure};
use crate::api::time;
use crate::api::*;
use crate::synth::hash;

use super::scoring::{
    check_external_boxes, missing_classes, score_external_entry, synth_detections, synthesize_result,
};
use super::{
    BenchCtx, EntryFixture, EntrySkill, MockBench, MockBenchData, apply_result, bad, empty_generation, err,
    find_bench, find_bench_mut, find_entry, find_entry_idx, find_entry_mut, find_loop, find_loop_mut,
    new_entry, plan_passes, snapshot_bench, sorted_entries,
};

const LOOP_GEN_S: f64 = 4.0;
const LOOP_TEACHER_S: f64 = 2.0;

fn diff_items<T: Clone + PartialEq>(
    seen: &mut HashMap<String, Option<T>>,
    items: &[T],
    id_of: impl Fn(&T) -> &str,
    wrap: impl Fn(Box<T>) -> BenchEvent,
    updates: &mut Vec<BenchEvent>,
    removed: &mut Vec<BenchEvent>,
) {
    for item in items {
        let id = id_of(item);
        if seen.get(id).and_then(Option::as_ref) != Some(item) {
            seen.insert(id.into(), Some(item.clone()));
            updates.push(wrap(Box::new(item.clone())));
        }
    }
    let gone: Vec<String> = seen
        .iter()
        .filter(|(id, v)| v.is_some() && !items.iter().any(|x| id_of(x) == id.as_str()))
        .map(|(id, _)| id.clone())
        .collect();
    for id in gone {
        seen.insert(id.clone(), None);
        removed.push(BenchEvent::Removed(BenchRemoved { id }));
    }
}

pub(super) fn pass_at(
    plan: &BenchPlan,
    images: u64,
    conditions: bool,
    done: u64,
) -> (Option<String>, Option<u8>) {
    let pass = (done / images.max(1)) as usize;
    if pass == 0 || !conditions {
        return (None, None);
    }
    plan.conditions
        .iter()
        .flat_map(|c| c.severities.iter().map(move |&s| (c.condition.clone(), s)))
        .nth(pass - 1)
        .map_or((None, None), |(c, s)| (Some(c), Some(s)))
}

fn step_loop(lp: &mut BenchLoop, t: f64, now: i64) {
    let gens = lp.config.generations.unwrap_or(1).max(1) as usize;
    let mut t = t.max(0.0);
    if lp.generations[0].map50_95.is_none() {
        if t < LOOP_TEACHER_S {
            lp.phase = Some(BenchLoopPhase::Benchmarking);
            return;
        }
        let g0 = &mut lp.generations[0];
        (g0.score, g0.map50_95, g0.ci95) = (Some(50.0), Some(0.40), Some([0.37, 0.43]));
        t -= LOOP_TEACHER_S;
    }
    let base = lp.generations[0].clone();
    let (base_map, base_score) = (base.map50_95.unwrap_or(0.4), base.score.unwrap_or(50.0));
    let done = ((t / LOOP_GEN_S) as usize).min(gens);
    lp.generations.truncate(1);
    for k in 1..=done {
        let map = base_map + 0.03 * k as f32;
        lp.generations.push(BenchGeneration {
            generation: k as u32,
            labels: Some(BenchLabels {
                threshold: 0.5,
                images: 400,
                labeled_images: 380,
                boxes: 1500 + 20 * k as u64,
                excluded: 0,
                dataset_id: format!("ds_{}g{k}", lp.id),
            }),
            run_id: None,
            model_id: None,
            model_name: Some(format!("{} gen {k}-best", lp.name)),
            entry_id: None,
            score: Some(base_score + 2.0 * k as f32),
            map50_95: Some(map),
            ci95: Some([map - 0.02, map + 0.02]),
        });
    }
    if done == gens {
        let last = lp.generations.last().and_then(|g| g.map50_95);
        let ci0 = base.ci95.unwrap_or([base_map, base_map]);
        lp.verdict = Some(match last {
            Some(m) if m > ci0[1] => BenchLoopVerdict::Improved,
            Some(m) if m < ci0[0] => BenchLoopVerdict::Regressed,
            _ => BenchLoopVerdict::Held,
        });
        (lp.status, lp.phase, lp.finished) = (BenchLoopStatus::Done, None, Some(time::format(now)));
        return;
    }
    let within = t - done as f64 * LOOP_GEN_S;
    lp.phase = Some(if within < 1.5 {
        BenchLoopPhase::Labeling
    } else if within < 3.5 {
        BenchLoopPhase::Training
    } else {
        BenchLoopPhase::Benchmarking
    });
    lp.generations.push(empty_generation(done as u32 + 1));
}

pub(super) fn advance(data: &mut MockBenchData, dt: f64, now: i64) {
    if dt <= 0.0 {
        return;
    }
    for b in &mut data.benches {
        let mut model_slot_busy = false;
        for ef in &mut b.entries {
            let is_model = matches!(ef.entry.contestant, BenchContestant::Model { .. });
            if is_model && ef.entry.status == BenchEntryStatus::Queued && !model_slot_busy {
                ef.entry.status = BenchEntryStatus::Running;
                ef.live = Some((0, dt));
            }
            if let Some((base, t0)) = ef.live
                && ef.entry.status == BenchEntryStatus::Running
            {
                let rate = if is_model { 180.0 } else { 14.0 };
                let done = (base + ((dt - t0).max(0.0) * rate) as u64).min(ef.entry.progress.total);
                ef.entry.progress.done = done;
                if done >= ef.entry.progress.total {
                    ef.entry.status = BenchEntryStatus::Done;
                    ef.entry.finished = Some(time::format(now));
                    ef.live = None;
                    let res = synthesize_result(&b.bench, &b.images, &ef.entry, ef.skill);
                    apply_result(&mut ef.entry, &res);
                    ef.cached_result = Some(res);
                } else {
                    (ef.entry.progress.condition, ef.entry.progress.severity) =
                        pass_at(&b.bench.plan, ef.entry.images, ef.entry.conditions, done);
                }
            }
            model_slot_busy |= is_model && ef.entry.status.is_active();
        }
        for lp in &mut b.loops {
            if let Some(&t0) = b.loop_live.get(&lp.id)
                && lp.status == BenchLoopStatus::Running
            {
                step_loop(lp, dt - t0, now);
            }
        }
    }
}

impl MockBench {
    pub fn entries(&self, id: &str, ctx: BenchCtx<'_>) -> ApiResult<Vec<BenchEntry>> {
        self.with(ctx, |d, _, _| Ok(sorted_entries(find_bench(&d.benches, id)?)))
    }

    pub fn entry(&self, id: &str, entry_id: &str, ctx: BenchCtx<'_>) -> ApiResult<BenchEntry> {
        self.with(ctx, |d, _, _| {
            Ok(find_entry(&find_bench(&d.benches, id)?.entries, entry_id)?.entry.clone())
        })
    }

    pub fn send_predictions(
        &self,
        id: &str,
        entry_id: &str,
        req: &BenchPredictions,
        ctx: BenchCtx<'_>,
    ) -> ApiResult<BenchEntry> {
        check_external_boxes(&req.predictions)?;
        self.with(ctx, |d, _, _| {
            let ef = find_entry_mut(&mut find_bench_mut(&mut d.benches, id)?.entries, entry_id)?;
            let records = ef.open_records.as_mut().ok_or_else(|| {
                err("bench_entry_not_open", format!("Entry '{entry_id}' is not an open external entry."))
            })?;
            records.extend(req.predictions.iter().cloned());
            ef.entry.progress.done = records.len() as u64;
            Ok(ef.entry.clone())
        })
    }

    pub fn finish_entry(&self, id: &str, entry_id: &str, ctx: BenchCtx<'_>) -> ApiResult<BenchEntry> {
        self.with(ctx, |d, _, now| {
            let b = find_bench_mut(&mut d.benches, id)?;
            let idx = find_entry_idx(&b.entries, entry_id)?;
            let records = b.entries[idx].open_records.clone().ok_or_else(|| {
                err("bench_entry_not_open", format!("Entry '{entry_id}' is not an open external entry."))
            })?;
            let cur = b.entries[idx].entry.clone();
            let (entry, res) = score_external_entry(
                b,
                (cur.id, cur.name, cur.created, time::format(now)),
                cur.scored,
                &records,
            )?;
            b.entries[idx].entry = entry.clone();
            b.entries[idx].open_records = None;
            b.entries[idx].cached_result = Some(res);
            Ok(entry)
        })
    }

    pub fn start_entry(&self, id: &str, req: &StartBenchEntry, ctx: BenchCtx<'_>) -> ApiResult<BenchEntry> {
        self.with(ctx, |d, dt, now| {
            d.seq += 1;
            let seq = d.seq;
            let b = find_bench_mut(&mut d.benches, id)?;
            let eid = format!("be_{:04x}", (hash(&format!("be-{seq}")) & 0xFFFF).max(1));
            let created = format!("{}.{:03}Z", time::format(now).trim_end_matches('Z'), seq % 1000);
            let passes = plan_passes(&b.bench.plan) as u64;
            let custom_name = req.name.clone().filter(|s| !s.trim().is_empty());

            let fixture = match &req.contestant {
                BenchContestantSpec::Model { model_id } => {
                    let m = ctx
                        .1
                        .iter()
                        .find(|m| m.id == *model_id)
                        .ok_or_else(|| err("model_not_found", format!("No model {model_id}")))?;
                    let missing = missing_classes(&b.bench.classes, &m.classes);
                    ensure!(
                        missing.len() != b.bench.classes.len(),
                        err(
                            "bench_class_mismatch",
                            format!("None of {}'s classes match {}.", m.name, b.bench.name)
                        )
                    );
                    let imgs = req
                        .max_images
                        .map_or(b.images.len() as u64, |n| (n as u64).min(b.images.len() as u64));
                    ensure!(imgs > 0, bad("max_images must be at least 1."));
                    let run_conds = req.conditions.unwrap_or(true) && !b.bench.plan.conditions.is_empty();
                    let busy = b.entries.iter().any(|e| {
                        matches!(e.entry.contestant, BenchContestant::Model { .. })
                            && e.entry.status.is_active()
                    });
                    let base_map = m.metrics.as_ref().map_or(0.58, |x| x.map50_95)
                        * ((b.bench.classes.len() - missing.len()) as f32 / b.bench.classes.len() as f32);
                    let contestant = BenchContestant::Model {
                        model_id: m.id.clone(),
                        arch: m.arch.as_str().into(),
                        params: m.params,
                        imgsz: m.imgsz,
                    };
                    let mut entry = new_entry(
                        eid,
                        &b.bench,
                        custom_name.unwrap_or_else(|| m.name.clone()),
                        contestant,
                        created,
                    );
                    entry.status = if busy { BenchEntryStatus::Queued } else { BenchEntryStatus::Running };
                    (entry.images, entry.conditions) = (imgs, run_conds);
                    entry.progress.total = imgs * (1 + if run_conds { passes } else { 0 });
                    entry.missing_classes = missing;
                    entry.speed = Some(BenchSpeed {
                        device: "gpu:0".into(),
                        ms_per_image: if m.arch == Arch::N { 2.4 } else { 4.1 },
                    });
                    let sk = EntrySkill::new(
                        base_map.clamp(0.15, 0.94),
                        0.92,
                        0.042,
                        0.79,
                        (base_map * 0.92).clamp(0.1, 0.88),
                    );
                    EntryFixture { live: Some((0, dt)), ..EntryFixture::new(entry, sk) }
                }
                BenchContestantSpec::Agent { agent, model, effort } => {
                    let eff = effort.unwrap_or(if *agent == LabelAgentId::Antigravity {
                        LabelEffort::Low
                    } else {
                        LabelEffort::Medium
                    });
                    let imgs = req.max_images.unwrap_or(48).min(b.images.len() as u32) as u64;
                    ensure!(imgs > 0, bad("max_images must be at least 1."));
                    let run_conds = req.conditions.unwrap_or(false) && !b.bench.plan.conditions.is_empty();
                    let total = imgs * (1 + if run_conds { passes } else { 0 });
                    let default_name = match model.as_deref() {
                        Some(m) if !m.is_empty() => format!("{} ({m})", agent.display_name()),
                        _ => agent.display_name().into(),
                    };
                    let calls = total.div_ceil(if *agent == LabelAgentId::Claude { 4 } else { 8 });
                    let contestant =
                        BenchContestant::Agent { agent: *agent, model: model.clone(), effort: eff };
                    let mut entry =
                        new_entry(eid, &b.bench, custom_name.unwrap_or(default_name), contestant, created);
                    (entry.images, entry.conditions, entry.progress.total) = (imgs, run_conds, total);
                    entry.usage = Some(LabelUsage {
                        calls,
                        input_tokens: calls * 1_600,
                        cached_input_tokens: 0,
                        output_tokens: calls * 260,
                        cost_usd: (*agent == LabelAgentId::Claude).then_some(calls as f64 * 0.0025),
                    });
                    EntryFixture {
                        live: Some((0, dt)),
                        ..EntryFixture::new(entry, EntrySkill::new(0.49, 1.05, 0.068, 0.75, 0.34))
                    }
                }
                BenchContestantSpec::External { scored, open, predictions } => {
                    let name = req
                        .name
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .ok_or_else(|| bad("External entries require a name."))?
                        .to_string();
                    check_external_boxes(predictions)?;
                    let skill = EntrySkill::new(0.6, 0.95, 0.05, 0.78, 0.5);
                    if *open {
                        let mut entry = new_entry(eid, &b.bench, name, BenchContestant::External, created);
                        (entry.conditions, entry.scored) = (false, *scored);
                        entry.progress.done = predictions.len() as u64;
                        entry.progress.total = b.images.len() as u64 * (1 + passes);
                        EntryFixture {
                            open_records: Some(predictions.clone()),
                            ..EntryFixture::new(entry, skill)
                        }
                    } else {
                        let (entry, res) = score_external_entry(
                            b,
                            (eid, name, created, time::format(now)),
                            *scored,
                            predictions,
                        )?;
                        EntryFixture { cached_result: Some(res), ..EntryFixture::new(entry, skill) }
                    }
                }
            };
            let out = fixture.entry.clone();
            b.entries.push(fixture);
            Ok(out)
        })
    }

    pub fn result(&self, id: &str, entry_id: &str, ctx: BenchCtx<'_>) -> ApiResult<BenchResult> {
        self.with(ctx, |d, _, _| {
            let b = find_bench_mut(&mut d.benches, id)?;
            let idx = find_entry_idx(&b.entries, entry_id)?;
            ensure!(
                b.entries[idx].entry.status == BenchEntryStatus::Done,
                err("bench_entry_not_done", "The entry has not finished yet.")
            );
            if let Some(res) = &b.entries[idx].cached_result {
                return Ok(res.clone());
            }
            let res = synthesize_result(&b.bench, &b.images, &b.entries[idx].entry, b.entries[idx].skill);
            b.entries[idx].cached_result = Some(res.clone());
            Ok(res)
        })
    }

    pub fn entry_images(
        &self,
        id: &str,
        entry_id: &str,
        sort: &str,
        offset: u32,
        limit: u32,
        ctx: BenchCtx<'_>,
    ) -> ApiResult<BenchEntryImagePage> {
        ensure!(sort == "worst" || sort == "order", err("invalid_query", "sort must be `worst` or `order`."));
        self.with(ctx, |d, _, _| {
            let b = find_bench(&d.benches, id)?;
            let ef = find_entry(&b.entries, entry_id)?;
            ensure!(
                ef.entry.status == BenchEntryStatus::Done,
                err("bench_entry_not_done", "The entry has not finished yet.")
            );
            let n = (ef.entry.images as usize).min(b.images.len());
            let best_conf = if ef.entry.scored { (0.42 - 0.18 * ef.skill.map).clamp(0.15, 0.5) } else { 0.0 };
            let mut items: Vec<(usize, BenchEntryImage)> = b.images[..n]
                .iter()
                .enumerate()
                .map(|(idx, im)| {
                    let dets = synth_detections(im, &ef.entry, ef.skill, best_conf);
                    let out = folo_bench::score::outcome(
                        &folo_bench::Sample { truths: im.boxes.clone(), detections: dets },
                        b.bench.classes.len(),
                        ef.entry.scored,
                        best_conf,
                    );
                    (
                        idx,
                        BenchEntryImage {
                            image: im.to_bench_image(im.boxes.clone()),
                            detections: out.detections,
                            missed: out.missed,
                            wrong: out.wrong,
                        },
                    )
                })
                .collect();
            if sort == "worst" {
                items.sort_by(|a, b| {
                    (b.1.missed + b.1.wrong).cmp(&(a.1.missed + a.1.wrong)).then_with(|| a.0.cmp(&b.0))
                });
            }
            let lim = if limit == 0 { 100 } else { limit.min(1000) } as usize;
            Ok(BenchEntryImagePage {
                total: items.len() as u64,
                conf: Some(best_conf),
                images: items.into_iter().skip(offset as usize).take(lim).map(|(_, x)| x).collect(),
            })
        })
    }

    pub fn stop_entry(&self, id: &str, entry_id: &str, ctx: BenchCtx<'_>) -> ApiResult<BenchEntry> {
        self.with(ctx, |d, _, now| {
            let ef = find_entry_mut(&mut find_bench_mut(&mut d.benches, id)?.entries, entry_id)?;
            ensure!(
                ef.entry.status.is_active(),
                err("bench_entry_not_active", "The entry is no longer running.")
            );
            (ef.entry.status, ef.entry.finished, ef.open_records, ef.live) =
                (BenchEntryStatus::Stopped, Some(time::format(now)), None, None);
            Ok(ef.entry.clone())
        })
    }

    pub fn delete_entry(&self, id: &str, entry_id: &str, ctx: BenchCtx<'_>) -> ApiResult<()> {
        self.with(ctx, |d, _, _| {
            let b = find_bench_mut(&mut d.benches, id)?;
            ensure!(
                !find_entry(&b.entries, entry_id)?.entry.status.is_active(),
                err("bench_entry_active", "Stop the entry before deleting it.")
            );
            ensure!(
                !b.loops.iter().any(|l| l.status.is_active()
                    && l.generations.iter().any(|g| g.entry_id.as_deref() == Some(entry_id))),
                err("bench_entry_in_loop", "A running self-improvement loop uses this entry.")
            );
            b.entries.retain(|e| e.entry.id != entry_id);
            Ok(())
        })
    }

    pub fn loops(&self, id: &str, ctx: BenchCtx<'_>) -> ApiResult<Vec<BenchLoop>> {
        self.with(ctx, |d, _, _| {
            let mut out = find_bench(&d.benches, id)?.loops.clone();
            out.sort_by(|a, b| b.created.cmp(&a.created));
            Ok(out)
        })
    }

    pub fn start_loop(&self, id: &str, req: &StartBenchLoop, ctx: BenchCtx<'_>) -> ApiResult<BenchLoop> {
        self.with(ctx, |d, dt, now| {
            let teacher = ctx.1.iter().find(|m| m.id == req.teacher).ok_or_else(|| err("model_not_found", format!("No model {}", req.teacher)))?;
            d.seq += 1;
            let seq = d.seq;
            let b = find_bench_mut(&mut d.benches, id)?;
            ensure!(
                teacher.classes.len() == b.bench.classes.len() && teacher.classes.iter().zip(&b.bench.classes).all(|(a, c)| a.eq_ignore_ascii_case(c)),
                err("bench_class_mismatch", format!("{} does not have {}'s classes in order.", teacher.name, b.bench.name))
            );
            let gens = req.generations.unwrap_or(1);
            ensure!((1..=5).contains(&gens), bad("generations must be 1 to 5."));
            let lid = format!("bl_{:04x}", (hash(&format!("bl-{seq}")) & 0xFFFF).max(1));
            let name = req.name.clone().filter(|s| !s.trim().is_empty()).unwrap_or_else(|| format!("{} loop", teacher.name));
            let te = b.entries.iter().find(|e| {
                matches!(&e.entry.contestant, BenchContestant::Model { model_id, .. } if *model_id == teacher.id)
                    && e.entry.status == BenchEntryStatus::Done
                    && e.entry.fingerprint == b.bench.fingerprint
            });
            let g0 = BenchGeneration {
                generation: 0, labels: None, run_id: teacher.run_id.clone(), model_id: Some(teacher.id.clone()),
                model_name: Some(teacher.name.clone()), entry_id: te.map(|e| e.entry.id.clone()),
                score: te.and_then(|e| e.entry.score.as_ref().map(|s| s.total)),
                map50_95: te.and_then(|e| e.entry.map50_95), ci95: te.and_then(|e| e.entry.ci95),
            };
            let phase = if g0.map50_95.is_some() { BenchLoopPhase::Labeling } else { BenchLoopPhase::Benchmarking };
            let mut generations = vec![g0];
            if phase == BenchLoopPhase::Labeling { generations.push(empty_generation(1)); }
            let mut config = req.clone();
            config.generations = Some(gens);
            config.student.arch.get_or_insert_with(|| teacher.arch.as_str().into());
            config.student.epochs.get_or_insert(30);
            config.student.imgsz.get_or_insert(teacher.imgsz);
            let lp = BenchLoop {
                id: lid, bench_id: b.bench.id.clone(), name, status: BenchLoopStatus::Running, phase: Some(phase),
                created: time::format(now), finished: None, config, generations, verdict: None, error: None, hint: None,
            };
            b.loops.insert(0, lp.clone());
            b.loop_live.insert(lp.id.clone(), dt);
            Ok(lp)
        })
    }

    pub fn stop_loop(&self, id: &str, loop_id: &str, ctx: BenchCtx<'_>) -> ApiResult<BenchLoop> {
        self.with(ctx, |d, _, now| {
            let lp = find_loop_mut(&mut find_bench_mut(&mut d.benches, id)?.loops, loop_id)?;
            ensure!(lp.status.is_active(), err("bench_loop_not_active", "The loop is no longer running."));
            (lp.status, lp.phase, lp.finished) = (BenchLoopStatus::Stopped, None, Some(time::format(now)));
            Ok(lp.clone())
        })
    }

    pub fn delete_loop(&self, id: &str, loop_id: &str, ctx: BenchCtx<'_>) -> ApiResult<()> {
        self.with(ctx, |d, _, _| {
            let b = find_bench_mut(&mut d.benches, id)?;
            ensure!(
                !find_loop(&b.loops, loop_id)?.status.is_active(),
                err("bench_loop_active", "Stop the loop before deleting it.")
            );
            b.loops.retain(|l| l.id != loop_id);
            Ok(())
        })
    }

    pub fn events(
        this: Arc<Self>,
        id: &str,
        datasets: Vec<DatasetFixture>,
        models: Vec<Model>,
    ) -> ApiResult<BenchSubscription> {
        let initial = this.get(id, (&datasets, &models))?;
        let (tx, rx) = channel();
        let (sub, cancel) = BenchSubscription::new(rx);
        let _ = tx.send(BenchEvent::Bench(Box::new(initial)));
        if this.frozen {
            return Ok(sub);
        }
        let bid = id.to_string();
        let read_snap = move |b: &Self| {
            b.with((&datasets, &models), |d, _, _| {
                let bf = find_bench(&d.benches, &bid)?;
                Ok((
                    snapshot_bench(bf),
                    bf.entries.iter().map(|e| e.entry.clone()).collect::<Vec<_>>(),
                    bf.loops.clone(),
                ))
            })
        };
        let (bench0, entries0, loops0) = read_snap(&this)?;
        let mut seen_bench = Some(bench0);
        let mut seen: HashMap<String, Option<BenchEntry>> =
            entries0.into_iter().map(|e| (e.id.clone(), Some(e))).collect();
        let mut seen_loops: HashMap<String, Option<BenchLoop>> =
            loops0.into_iter().map(|l| (l.id.clone(), Some(l))).collect();
        std::thread::spawn(move || {
            while !cancel.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_millis(450));
                if cancel.load(Ordering::Relaxed) {
                    break;
                }
                let Ok((bench_snap, entries, loops)) = read_snap(&this) else { break };
                let (mut out, mut removed) = (Vec::new(), Vec::new());
                diff_items(&mut seen, &entries, |e| &e.id, BenchEvent::Entry, &mut out, &mut removed);
                diff_items(&mut seen_loops, &loops, |l| &l.id, BenchEvent::Loop, &mut out, &mut removed);
                out.extend(removed);
                if seen_bench.as_ref() != Some(&bench_snap) {
                    seen_bench = Some(bench_snap.clone());
                    out.push(BenchEvent::Bench(Box::new(bench_snap)));
                }
                if out.into_iter().any(|ev| tx.send(ev).is_err()) {
                    return;
                }
            }
        });
        Ok(sub)
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use crate::api::mock::MockBackend;
    use crate::api::*;

    fn model_entry(model_id: &str) -> StartBenchEntry {
        StartBenchEntry {
            contestant: BenchContestantSpec::Model { model_id: model_id.into() },
            name: None,
            max_images: None,
            conditions: None,
        }
    }

    fn design_req(agent: LabelAgentId) -> DesignBench {
        DesignBench { agent, model: None, effort: None, note: String::new() }
    }

    fn fresh_running_loop(generations: u32) -> BenchLoop {
        let mut lp = MockBackend::new(0, true).bench_loops("bn_5e12").unwrap().remove(0);
        lp.status = BenchLoopStatus::Running;
        lp.config.generations = Some(generations);
        lp.generations.truncate(1);
        lp
    }

    #[test]
    fn demo_lists_three_benchmarks_and_ranks_finished_entries_first() {
        let m = MockBackend::new(0, true);
        let list = m.benches().unwrap();
        let ids: Vec<&str> = list.iter().map(|b| b.id.as_str()).collect();
        assert!(["bn_3c90", "bn_5e12", "bn_7a04"].iter().all(|id| ids.contains(id)), "{ids:?}");
        let entries = m.bench_entries("bn_3c90").unwrap();
        let first_open = entries.iter().position(|e| e.status != BenchEntryStatus::Done).unwrap();
        assert!(entries[first_open..].iter().all(|e| e.status != BenchEntryStatus::Done));
        let complete: Vec<f32> = entries
            .iter()
            .filter(|e| e.status == BenchEntryStatus::Done && !e.score.as_ref().unwrap().partial)
            .map(|e| e.score.as_ref().unwrap().total)
            .collect();
        assert!(complete.windows(2).all(|w| w[0] >= w[1]), "{complete:?}");
        let off = MockBackend::new(0, true).without_bench();
        assert_eq!(off.benches().unwrap_err().code, "not_supported");
        assert!(!off.system().unwrap().features.iter().any(|f| f == FEATURE_VISION_BENCH));
    }

    #[test]
    fn a_plan_changes_only_until_an_entry_runs_and_a_refusal_changes_nothing() {
        let m = MockBackend::new(0, true);
        let design = m.design_bench("bn_7a04", &design_req(LabelAgentId::Claude)).unwrap();
        assert!(!design.plan.conditions.is_empty());
        let before = m.benches().unwrap().into_iter().find(|b| b.id == "bn_7a04").unwrap();
        let upd = |name, plan| UpdateBench { name, description: None, plan: Some(plan) };
        let after = m.update_bench("bn_7a04", &upd(None, design.plan.clone())).unwrap();
        assert_eq!(after.plan.conditions.len(), design.plan.conditions.len());
        assert_ne!(after.fingerprint, before.fingerprint);
        m.start_bench_entry("bn_7a04", &model_entry(&m.models().unwrap()[0].id)).unwrap();
        assert_eq!(
            m.update_bench("bn_7a04", &upd(Some("renamed".into()), before.plan)).unwrap_err().code,
            "bench_frozen"
        );
        assert_eq!(m.benches().unwrap().into_iter().find(|b| b.id == "bn_7a04").unwrap().name, before.name);
    }

    #[test]
    fn antigravity_agent_is_seeded_and_runs_in_mock_bench() {
        let m = MockBackend::new(0, true);
        let agents = m.label_agents().unwrap();
        let agy = agents.iter().find(|a| a.id == LabelAgentId::Antigravity).expect("antigravity fixture");
        assert!(agy.available && !agy.fast && agy.default_effort == LabelEffort::Low);
        assert!(agy.models.iter().any(|model| model.id == "gemini-4-neon"));
        let design = m.design_bench("bn_7a04", &design_req(LabelAgentId::Antigravity)).unwrap();
        let by = design.plan.designed_by.unwrap();
        assert_eq!(
            (by.agent, by.model.as_deref(), design.usage.cost_usd),
            (LabelAgentId::Antigravity, Some("gemini-4-neon"), None)
        );
        let req = StartBenchEntry {
            contestant: BenchContestantSpec::Agent {
                agent: LabelAgentId::Antigravity,
                model: Some("gemini-4-neon".into()),
                effort: None,
            },
            name: None,
            max_images: Some(16),
            conditions: Some(false),
        };
        let entry = m.start_bench_entry("bn_7a04", &req).unwrap();
        assert_eq!(
            entry.contestant,
            BenchContestant::Agent {
                agent: LabelAgentId::Antigravity,
                model: Some("gemini-4-neon".into()),
                effort: LabelEffort::Low
            }
        );
        let usage = entry.usage.unwrap();
        assert_eq!((usage.calls, usage.cost_usd), (2, None));
    }

    #[test]
    fn external_boxes_with_reversed_corners_or_no_number_are_refused_not_scored() {
        let m = MockBackend::new(0, true);
        let images = m.bench_images("bn_7a04", 0, 1000, None).unwrap().images;
        let upload = |x1: f32, x2: f32| StartBenchEntry {
            contestant: BenchContestantSpec::External {
                scored: false,
                open: false,
                predictions: images
                    .iter()
                    .map(|im| BenchPrediction {
                        image: im.id.clone(),
                        condition: None,
                        severity: None,
                        boxes: vec![BenchDetection { class: 0, score: 1.0, x1, y1: 10.0, x2, y2: 40.0 }],
                    })
                    .collect(),
            },
            name: Some("external".into()),
            max_images: None,
            conditions: None,
        };
        for (x1, x2, substr) in [(50.0, 10.0, "is less than"), (10.0, f32::INFINITY, "not a finite number")] {
            let e = m.start_bench_entry("bn_7a04", &upload(x1, x2)).unwrap_err();
            assert!(e.code == "invalid_body" && e.message.contains(substr), "{e:?}");
        }
        assert!(m.bench_entries("bn_7a04").unwrap().iter().all(|e| e.name != "external"));
        m.start_bench_entry("bn_7a04", &upload(10.0, 10.0)).unwrap();
    }

    #[test]
    fn entry_images_come_worst_first_and_conditions_keep_the_size() {
        let m = MockBackend::new(0, true);
        let page = m.bench_entry_images("bn_3c90", "be_3c01", "worst", 0, 24).unwrap();
        assert_eq!(page.images.len(), 24);
        let bad: Vec<u32> = page.images.iter().map(|i| i.missed + i.wrong).collect();
        assert!(bad.windows(2).all(|w| w[0] >= w[1]), "{bad:?}");
        assert_eq!(
            m.bench_entry_images("bn_3c90", "be_3c01", "best", 0, 24).unwrap_err().code,
            "invalid_query"
        );
        let first = m.bench_images("bn_3c90", 0, 1, None).unwrap().images.remove(0);
        let px = |c| match m.bench_image("bn_3c90", &first.id, c, Some(160)).unwrap() {
            ImageData::Rgba { width, height, pixels } => (width, height, pixels),
            ImageData::Encoded(_) => panic!("the mock renders pixels"),
        };
        let (plain, hazy) = (px(None), px(Some(("haze", 3))));
        assert_eq!((plain.0, plain.1), (hazy.0, hazy.1));
        assert_ne!(plain.2, hazy.2);
    }

    #[test]
    fn entry_images_page_by_offset_past_the_first_hundred() {
        let m = MockBackend::new(0, true);
        let all = m.bench_entry_images("bn_3c90", "be_3c01", "order", 0, 1000).unwrap();
        assert!(all.total > 100 && all.images.len() as u64 == all.total);
        let page = m.bench_entry_images("bn_3c90", "be_3c01", "order", 120, 24).unwrap();
        assert_eq!(page.images[0].image.id, all.images[120].image.id);
    }

    #[test]
    fn the_stream_sends_what_changes_after_it_opens() {
        let m = MockBackend::new(0, false);
        let entry = m.start_bench_entry("bn_7a04", &model_entry(&m.models().unwrap()[0].id)).unwrap();
        let sub = m.bench_events("bn_7a04").unwrap();
        assert!(matches!(sub.recv_timeout(Duration::from_secs(3)).unwrap(), BenchEvent::Bench(_)));
        m.stop_bench_entry("bn_7a04", &entry.id).unwrap();
        let next = || sub.recv_timeout(Duration::from_secs(3)).ok();
        let stopped = std::iter::from_fn(next)
            .find_map(|ev| match ev {
                BenchEvent::Entry(e) if e.id == entry.id && !e.status.is_active() => Some(e),
                _ => None,
            })
            .expect("the stop is streamed");
        assert_eq!(stopped.status, BenchEntryStatus::Stopped);
        m.delete_bench_entry("bn_7a04", &entry.id).unwrap();
        assert!(std::iter::from_fn(next).any(|ev| matches!(ev, BenchEvent::Removed(r) if r.id == entry.id)));
    }

    #[test]
    fn a_loop_starts_first_in_the_list() {
        let m = MockBackend::new(0, true);
        let models = m.models().unwrap();
        let teacher = m.bench_entries("bn_5e12").unwrap().into_iter().find_map(|e| match e.contestant {
            BenchContestant::Model { model_id, .. }
                if e.status == BenchEntryStatus::Done && models.iter().any(|x| x.id == model_id) =>
            {
                Some(model_id)
            }
            _ => None,
        });
        let ds = m.datasets().unwrap().into_iter().find(|d| d.splits.train > 0).unwrap();
        let req = StartBenchLoop {
            name: None,
            teacher: teacher.unwrap(),
            pool: BenchSource::Dataset { dataset_id: ds.id, split: Some(Split::Train) },
            generations: Some(2),
            min_confidence: None,
            student: BenchStudent { epochs: Some(10), ..BenchStudent::default() },
        };
        let l = m.start_bench_loop("bn_5e12", &req).unwrap();
        assert!(l.status.is_active() && m.bench_loops("bn_5e12").unwrap()[0].id == l.id);
    }

    #[test]
    fn a_started_loop_runs_its_generations_and_ends() {
        let mut lp = fresh_running_loop(2);
        (lp.generations[0].map50_95, lp.generations[0].score) = (None, None);
        super::step_loop(&mut lp, 1.0, 0);
        assert_eq!(lp.phase, Some(BenchLoopPhase::Benchmarking));
        super::step_loop(&mut lp, super::LOOP_TEACHER_S + 2.0, 0);
        assert_eq!((lp.phase, lp.generations.len()), (Some(BenchLoopPhase::Training), 2));
        assert!(lp.generations[0].map50_95.is_some() && lp.generations[1].map50_95.is_none());
        super::step_loop(&mut lp, super::LOOP_TEACHER_S + 2.0 * super::LOOP_GEN_S, 0);
        assert_eq!(
            (lp.status, lp.generations.len(), lp.verdict),
            (BenchLoopStatus::Done, 3, Some(BenchLoopVerdict::Improved))
        );
        assert!(lp.generations.iter().all(|g| g.map50_95.is_some()));
    }

    #[test]
    fn a_loop_verdict_compares_the_students_map_with_the_teachers_interval() {
        let mut lp = fresh_running_loop(1);
        (lp.generations[0].map50_95, lp.generations[0].ci95, lp.generations[0].score) =
            (Some(0.624), Some([0.607, 0.642]), Some(67.0));
        super::step_loop(&mut lp, super::LOOP_GEN_S, 0);
        assert_eq!(lp.verdict, Some(BenchLoopVerdict::Improved));
        lp.status = BenchLoopStatus::Running;
        lp.generations.truncate(1);
        (lp.generations[0].map50_95, lp.generations[0].ci95) = (Some(0.40), Some([0.37, 0.43]));
        super::step_loop(&mut lp, super::LOOP_GEN_S, 0);
        assert_eq!((lp.generations[1].map50_95, lp.verdict), (Some(0.43), Some(BenchLoopVerdict::Held)));
    }
}
