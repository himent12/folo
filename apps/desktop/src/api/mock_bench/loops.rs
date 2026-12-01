//! Self-improvement loops: listing, starting, stopping, deleting, and advancing started loops.

use crate::api::mock::ensure;
use crate::api::time;
use crate::api::*;
use crate::synth::hash;

use super::{
    BenchCtx, MockBench, bad, empty_generation, err, find_bench, find_bench_mut, find_loop, find_loop_mut,
};

impl MockBench {
    pub fn loops(&self, id: &str, ctx: BenchCtx<'_>) -> ApiResult<Vec<BenchLoop>> {
        self.with(ctx, |d, _, _| {
            let mut out = find_bench(&d.benches, id)?.loops.clone();
            out.sort_by(|a, b| b.created.cmp(&a.created));
            Ok(out)
        })
    }

    pub fn start_loop(&self, id: &str, req: &StartBenchLoop, ctx: BenchCtx<'_>) -> ApiResult<BenchLoop> {
        self.with(ctx, |d, dt, now| {
            let teacher = ctx.1.iter().find(|m| m.id == req.teacher)
                .ok_or_else(|| err("model_not_found", format!("No model {}", req.teacher)))?;
            d.seq += 1;
            let seq = d.seq;
            let b = find_bench_mut(&mut d.benches, id)?;
            ensure!(
                teacher.classes.len() == b.bench.classes.len()
                    && teacher.classes.iter().zip(&b.bench.classes).all(|(a, c)| a.eq_ignore_ascii_case(c)),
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
                generation: 0,
                labels: None,
                run_id: teacher.run_id.clone(),
                model_id: Some(teacher.id.clone()),
                model_name: Some(teacher.name.clone()),
                entry_id: te.map(|e| e.entry.id.clone()),
                score: te.and_then(|e| e.entry.score.as_ref().map(|s| s.total)),
                map50_95: te.and_then(|e| e.entry.map50_95),
                ci95: te.and_then(|e| e.entry.ci95),
            };
            let phase = if g0.map50_95.is_some() { BenchLoopPhase::Labeling } else { BenchLoopPhase::Benchmarking };
            let mut generations = vec![g0];
            if phase == BenchLoopPhase::Labeling {
                generations.push(empty_generation(1));
            }
            let mut config = req.clone();
            config.generations = Some(gens);
            config.student.arch.get_or_insert_with(|| teacher.arch.as_str().into());
            config.student.epochs.get_or_insert(30);
            config.student.imgsz.get_or_insert(teacher.imgsz);
            let lp = BenchLoop {
                id: lid,
                bench_id: b.bench.id.clone(),
                name,
                status: BenchLoopStatus::Running,
                phase: Some(phase),
                created: time::format(now),
                finished: None,
                config,
                generations,
                verdict: None,
                error: None,
                hint: None,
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
}

pub(super) const LOOP_GEN_S: f64 = 4.0;
pub(super) const LOOP_TEACHER_S: f64 = 2.0;

pub(super) fn step_loop(lp: &mut BenchLoop, t: f64, now: i64) {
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

#[cfg(test)]
mod tests {
    use crate::api::mock::MockBackend;
    use crate::api::*;

    fn fresh_running_loop(generations: u32) -> BenchLoop {
        let mut lp = MockBackend::new(0, true).bench_loops("bn_5e12").unwrap().remove(0);
        lp.status = BenchLoopStatus::Running;
        lp.config.generations = Some(generations);
        lp.generations.truncate(1);
        lp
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
