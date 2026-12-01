//! Deterministic in-process Vision Benchmarks fixtures behind [`super::mock::MockBackend`].

mod benches;
mod entries;
mod images;
pub(super) mod label;
mod live;
mod loops;
mod scoring;
mod seed;

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use super::mock::{DatasetFixture, MOCK_NOW};
use super::*;
use crate::synth::Scene;

use live::advance;
use seed::seed_data;

pub(super) type BenchCtx<'a> = (&'a [DatasetFixture], &'a [Model]);

#[derive(Clone)]
struct BenchImgSource {
    id: String,
    file: String,
    width: u32,
    height: u32,
    boxes: Vec<BBox>,
    seed: u64,
    classes: u32,
    max_objects: u32,
    small: bool,
}

impl BenchImgSource {
    fn scene(&self) -> Scene {
        Scene::generate(self.seed, self.classes, self.max_objects, self.small)
    }
    fn to_bench_image(&self, boxes: Vec<BBox>) -> BenchImage {
        BenchImage {
            id: self.id.clone(),
            file: self.file.clone(),
            width: self.width,
            height: self.height,
            boxes,
        }
    }
}

#[derive(Clone, Copy)]
struct EntrySkill {
    map: f32,
    fragility: f32,
    ece: f32,
    iou: f32,
    self_recall: f32,
}

impl EntrySkill {
    const fn new(map: f32, fragility: f32, ece: f32, iou: f32, self_recall: f32) -> Self {
        Self { map, fragility, ece, iou, self_recall }
    }
    const fn from_arr([map, fragility, ece, iou, self_recall]: [f32; 5]) -> Self {
        Self { map, fragility, ece, iou, self_recall }
    }
}

#[derive(Clone)]
struct EntryFixture {
    entry: BenchEntry,
    skill: EntrySkill,
    open_records: Option<Vec<BenchPrediction>>,
    cached_result: Option<BenchResult>,
    live: Option<(u64, f64)>,
}

impl EntryFixture {
    fn new(entry: BenchEntry, skill: EntrySkill) -> Self {
        Self { entry, skill, open_records: None, cached_result: None, live: None }
    }
}

struct BenchFixture {
    bench: Bench,
    images: Vec<BenchImgSource>,
    entries: Vec<EntryFixture>,
    loops: Vec<BenchLoop>,
    loop_live: HashMap<String, f64>,
}

type VariantCache = HashMap<(String, String, String, u8, u32), (u32, u32, Arc<Vec<u8>>)>;

pub(super) struct MockBench {
    pub enabled: bool,
    frozen: bool,
    started: Instant,
    state: Mutex<Option<MockBenchData>>,
    variant_cache: Mutex<VariantCache>,
}

struct MockBenchData {
    seq: u64,
    benches: Vec<BenchFixture>,
    agents: Vec<LabelAgent>,
    jobs: Vec<LabelJob>,
    label_images: HashMap<String, Vec<label::MockLabelImage>>,
    label_img_seq: HashMap<String, u64>,
    label_logs: HashMap<String, Vec<LogLine>>,
}

impl MockBench {
    pub fn new(frozen: bool, started: Instant) -> Self {
        Self {
            enabled: true,
            frozen,
            started,
            state: Mutex::new(None),
            variant_cache: Mutex::new(HashMap::new()),
        }
    }

    pub fn disabled(frozen: bool, started: Instant) -> Self {
        Self { enabled: false, ..Self::new(frozen, started) }
    }

    fn elapsed(&self) -> f64 {
        if self.frozen { 0.0 } else { self.started.elapsed().as_secs_f64() }
    }

    fn sim_now(&self) -> i64 {
        if self.frozen { MOCK_NOW } else { MOCK_NOW + self.started.elapsed().as_secs() as i64 }
    }

    fn with<T>(
        &self,
        ctx: BenchCtx<'_>,
        f: impl FnOnce(&mut MockBenchData, f64, i64) -> ApiResult<T>,
    ) -> ApiResult<T> {
        if !self.enabled {
            return Err(super::no_bench());
        }
        let mut guard = self.state.lock().unwrap();
        let data = guard.get_or_insert_with(|| seed_data(ctx.0, ctx.1));
        let (dt, now) = (self.elapsed(), self.sim_now());
        advance(data, dt, now);
        f(data, dt, now)
    }

    pub fn catalog(&self) -> ApiResult<BenchCatalog> {
        if !self.enabled { Err(super::no_bench()) } else { Ok(folo_bench::catalog()) }
    }
    pub fn agents(&self, ctx: BenchCtx<'_>) -> ApiResult<Vec<LabelAgent>> {
        self.with(ctx, |d, _, _| Ok(d.agents.clone()))
    }
    pub fn jobs(&self, ctx: BenchCtx<'_>) -> ApiResult<Vec<LabelJob>> {
        self.with(ctx, |d, _, _| Ok(d.jobs.clone()))
    }
}

fn bad(msg: impl Into<String>) -> ApiError {
    ApiError::new("invalid_body", msg)
}
fn err(code: &str, msg: impl Into<String>) -> ApiError {
    ApiError::new(code, msg)
}

macro_rules! finders {
    ($get:ident, $get_mut:ident; $ty:ty, $($field:ident).+, $code:literal, $noun:literal) => {
        fn $get<'a>(items: &'a [$ty], id: &str) -> ApiResult<&'a $ty> {
            items.iter().find(|x| x.$($field).+ == id).ok_or_else(|| err($code, format!("No {} {id}", $noun)))
        }
        fn $get_mut<'a>(items: &'a mut [$ty], id: &str) -> ApiResult<&'a mut $ty> {
            items.iter_mut().find(|x| x.$($field).+ == id).ok_or_else(|| err($code, format!("No {} {id}", $noun)))
        }
    };
    ($get:ident, $get_mut:ident, $pos:ident; $ty:ty, $($field:ident).+, $code:literal, $noun:literal) => {
        finders!($get, $get_mut; $ty, $($field).+, $code, $noun);
        fn $pos(items: &[$ty], id: &str) -> ApiResult<usize> {
            items.iter().position(|x| x.$($field).+ == id).ok_or_else(|| err($code, format!("No {} {id}", $noun)))
        }
    };
}

finders!(find_bench, find_bench_mut; BenchFixture, bench.id, "bench_not_found", "benchmark");
finders!(find_entry, find_entry_mut, find_entry_idx; EntryFixture, entry.id, "bench_entry_not_found", "entry");
finders!(find_loop, find_loop_mut; BenchLoop, id, "bench_loop_not_found", "loop");
finders!(find_job, find_job_mut, find_job_idx; LabelJob, id, "label_job_not_found", "labeling job");

fn new_entry(
    id: String,
    bench: &Bench,
    name: String,
    contestant: BenchContestant,
    created: String,
) -> BenchEntry {
    BenchEntry {
        id,
        bench_id: bench.id.clone(),
        name,
        contestant,
        status: BenchEntryStatus::Running,
        created,
        finished: None,
        progress: BenchProgress { done: 0, total: 0, condition: None, severity: None },
        images: bench.images,
        conditions: true,
        scored: true,
        fingerprint: bench.fingerprint.clone(),
        missing_classes: Vec::new(),
        score: None,
        map50_95: None,
        ci95: None,
        conditions_run: 0,
        speed: None,
        usage: None,
        error: None,
        hint: None,
    }
}

fn apply_result(entry: &mut BenchEntry, res: &BenchResult) {
    entry.score = res.entry.score.clone();
    entry.map50_95 = res.entry.map50_95;
    entry.ci95 = res.entry.ci95;
    entry.conditions_run = res.entry.conditions_run;
}

fn empty_generation(generation: u32) -> BenchGeneration {
    BenchGeneration {
        generation,
        labels: None,
        run_id: None,
        model_id: None,
        model_name: None,
        entry_id: None,
        score: None,
        map50_95: None,
        ci95: None,
    }
}

fn sorted_entries(b: &BenchFixture) -> Vec<BenchEntry> {
    let fp = &b.bench.fingerprint;
    let tier = |e: &BenchEntry| -> u8 {
        if e.status != BenchEntryStatus::Done {
            3
        } else if e.fingerprint != *fp {
            2
        } else if e.score.as_ref().is_some_and(|s| s.partial) {
            1
        } else {
            0
        }
    };
    let mut list: Vec<BenchEntry> = b.entries.iter().map(|e| e.entry.clone()).collect();
    list.sort_by(|a, b| {
        let (ta, tb) = (tier(a), tier(b));
        ta.cmp(&tb).then_with(|| {
            if ta < 3 {
                let (sa, sb) =
                    (a.score.as_ref().map_or(0.0, |s| s.total), b.score.as_ref().map_or(0.0, |s| s.total));
                sb.total_cmp(&sa).then_with(|| a.created.cmp(&b.created)).then_with(|| a.id.cmp(&b.id))
            } else {
                b.created.cmp(&a.created).then_with(|| a.id.cmp(&b.id))
            }
        })
    });
    list
}

fn snapshot_bench(b: &BenchFixture) -> Bench {
    let best = sorted_entries(b)
        .iter()
        .find(|e| e.status == BenchEntryStatus::Done && e.fingerprint == b.bench.fingerprint)
        .and_then(|e| {
            let s = e.score.as_ref()?;
            Some(BenchBest {
                entry_id: e.id.clone(),
                name: e.name.clone(),
                score: s.total,
                partial: s.partial,
            })
        });
    let active =
        b.entries.iter().any(|e| e.entry.status.is_active()) || b.loops.iter().any(|l| l.status.is_active());
    Bench { entries: b.entries.len() as u64, best, active, ..b.bench.clone() }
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
}
