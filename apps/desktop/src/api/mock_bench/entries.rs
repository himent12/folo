//! A benchmark's entries: listing, starting, results, per-image pages, stopping and deleting.

use crate::api::mock::ensure;
use crate::api::time;
use crate::api::*;
use crate::synth::hash;

use super::benches::plan_passes;
use super::scoring::{
    check_external_boxes, missing_classes, score_external_entry, synth_detections, synthesize_result,
};
use super::{
    BenchCtx, EntryFixture, EntrySkill, MockBench, bad, err, find_bench, find_bench_mut, find_entry,
    find_entry_idx, find_entry_mut, new_entry, sorted_entries,
};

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
                !b.loops.iter().any(|l| {
                    l.status.is_active()
                        && l.generations.iter().any(|g| g.entry_id.as_deref() == Some(entry_id))
                }),
                err("bench_entry_in_loop", "A running self-improvement loop uses this entry.")
            );
            b.entries.retain(|e| e.entry.id != entry_id);
            Ok(())
        })
    }
}
