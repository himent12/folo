//! Deterministic in-process Vision Benchmarks fixtures behind [`super::mock::MockBackend`].

mod entries;
pub(super) mod label;
mod scoring;

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use folo_bench::Condition;

use super::mock::{DatasetFixture, MOCK_NOW, ensure, thumb_size};
use super::{time, *};
use crate::synth::{Rng, Scene, hash};

use entries::advance;
use scoring::seed_data;

pub(super) type BenchCtx<'a> = (&'a [DatasetFixture], &'a [Model]);
type VariantCache = HashMap<(String, String, String, u8, u32), (u32, u32, Arc<Vec<u8>>)>;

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

fn plan_passes(plan: &BenchPlan) -> usize {
    plan.conditions.iter().map(|c| c.severities.len()).sum()
}

fn fingerprint_of(seed: u64, classes: &[String], images: usize, plan: &BenchPlan) -> String {
    fingerprint_of_source(seed, classes, images, None, plan)
}

fn fingerprint_of_source(
    seed: u64,
    classes: &[String],
    images: usize,
    source_tag: Option<&str>,
    plan: &BenchPlan,
) -> String {
    let mut h1 = hash(&format!("v{}:{seed}:{images}:{}", folo_bench::ENGINE_VERSION, classes.join(",")));
    if let Some(tag) = source_tag {
        h1 = (h1 ^ hash(&format!("src:{tag}"))).rotate_left(7).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
    for c in &plan.conditions {
        h1 = (h1 ^ hash(&format!("{}:{:?}:{:.3}", c.condition, c.severities, c.weight)))
            .rotate_left(13)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
    let h2 = hash(&format!("fp2:{h1:016x}:{}", plan.conditions.len()));
    let h3 = hash(&format!("fp3:{h2:016x}:{seed}"));
    let h4 = hash(&format!("fp4:{h3:016x}:{images}"));
    format!("{h1:016x}{h2:016x}{h3:016x}{h4:016x}")
}

fn propose_plan(bench: &Bench, req: &DesignBench) -> BenchPlan {
    let desc = format!("{} {}", bench.description, req.note).to_lowercase();
    let murky = ["water", "pond", "haze", "fog"].iter().any(|k| desc.contains(k));
    let night = ["night", "dusk", "dark", "light"].iter().any(|k| desc.contains(k));
    let conditions = [
        (
            "low_light",
            &[2, 3, 4, 5][..],
            if night { 2.5 } else { 1.5 },
            "Dim shifts and shadows raise shot noise and hide low-contrast edges.",
        ),
        ("haze", &[1, 3, 5], if murky { 3.0 } else { 1.5 }, "Scattering lowers contrast across the frame."),
        ("motion_blur", &[1, 3, 4], 2.0, "Moving parts smear during longer exposures."),
        ("defocus", &[1, 3], 1.0, "Objects step slightly out of the focal plane."),
        ("occlusion", &[1, 2, 3, 4], 2.5, "Clutter and overlapping objects hide part of the target."),
        ("distance", &[1, 3, 4], 2.0, "Objects seen farther from the camera shrink in pixel area."),
        ("sensor_noise", &[2, 4], 1.0, "High-ISO sensor grain at low illumination."),
    ]
    .into_iter()
    .map(|(c, sevs, weight, why)| BenchPlanCondition {
        condition: c.into(),
        severities: sevs.to_vec(),
        weight,
        why: Some(why.into()),
    })
    .collect();
    let def_model = match req.agent {
        LabelAgentId::Claude => "sonnet",
        LabelAgentId::Codex => "o3",
        LabelAgentId::Antigravity => "gemini-4-neon",
    };
    BenchPlan {
        conditions,
        rationale: Some(format!(
            "Tailored for {}: weighs low-light grain, partial occlusion, motion smear and scale loss over compression artifacts.",
            bench.name
        )),
        designed_by: Some(BenchDesigner {
            agent: req.agent,
            model: req.model.clone().or_else(|| Some(def_model.into())),
        }),
    }
}

fn validate_bench_text<'a>(name: &'a str, desc: &str) -> ApiResult<&'a str> {
    let name = name.trim();
    ensure!(
        !name.is_empty() && name.chars().count() <= 100 && !name.chars().any(char::is_control),
        bad("Benchmark name must be 1 to 100 printable characters.")
    );
    ensure!(desc.chars().count() <= 4000, bad("Description must be at most 4,000 characters."));
    Ok(name)
}

fn resolve_bench_plan(plan: &Option<BenchPlan>) -> ApiResult<BenchPlan> {
    match plan {
        Some(p) => folo_bench::check_plan(p).map_err(bad),
        None => Ok(folo_bench::default_plan()),
    }
}

fn scale_boxes(boxes: &[BBox], k: f32, ox: f32, oy: f32) -> Vec<BBox> {
    boxes
        .iter()
        .map(|b| BBox {
            class: b.class,
            x1: ox + b.x1 * k,
            y1: oy + b.y1 * k,
            x2: ox + b.x2 * k,
            y2: oy + b.y2 * k,
        })
        .collect()
}

fn distance_boxes(boxes: &[BBox], w: u32, h: u32, severity: u8) -> Vec<BBox> {
    const SCALES: [f32; 5] = [0.8, 0.65, 0.5, 0.375, 0.25];
    let k = SCALES[(severity.saturating_sub(1) as usize).min(4)];
    scale_boxes(boxes, k, w as f32 * (1.0 - k) * 0.5, h as f32 * (1.0 - k) * 0.5)
}

fn parse_cond_query(q: Option<(&str, u8)>) -> ApiResult<Option<(Condition, u8)>> {
    let Some((c, s)) = q.filter(|(c, _)| !c.is_empty()) else { return Ok(None) };
    let cond =
        Condition::parse(c).ok_or_else(|| err("invalid_query", format!("Unknown condition `{c}`.")))?;
    ensure!(
        (1..=BENCH_SEVERITIES).contains(&s),
        err("invalid_query", format!("Severity {s} must be 1..={BENCH_SEVERITIES}."))
    );
    Ok(Some((cond, s)))
}

fn sample_source(pool: &[BenchImgSource], seed: u64, max_images: usize) -> Vec<BenchImgSource> {
    let mut order: Vec<usize> = (0..pool.len()).collect();
    let mut rng = Rng::new(seed ^ 0x5A17_BEEF);
    for i in (1..order.len()).rev() {
        order.swap(i, rng.below((i + 1) as u32) as usize);
    }
    order
        .into_iter()
        .take(max_images)
        .enumerate()
        .map(|(idx, src_idx)| {
            let mut im = pool[src_idx].clone();
            im.id = (idx + 1).to_string();
            im
        })
        .collect()
}

fn resolve_source(
    source: &BenchSource,
    datasets: &[DatasetFixture],
    jobs: &[LabelJob],
    default_split: Split,
) -> ApiResult<(BenchSource, String, Vec<String>, Vec<BenchImgSource>)> {
    match source {
        BenchSource::Dataset { dataset_id, split } => {
            let sp = split.unwrap_or(default_split);
            let f = datasets
                .iter()
                .find(|d| d.ds.id == *dataset_id)
                .ok_or_else(|| err("dataset_not_found", format!("No dataset {dataset_id}")))?;
            let pool = f
                .images
                .iter()
                .enumerate()
                .filter(|(_, im)| im.split == sp)
                .map(|(i, im)| BenchImgSource {
                    id: im.id.clone(),
                    file: im.file.rsplit('/').next().unwrap_or(&im.file).into(),
                    width: im.width,
                    height: im.height,
                    boxes: im.boxes.clone(),
                    seed: f.seed ^ (i as u64).wrapping_mul(0x9E37),
                    classes: f.ds.classes.len() as u32,
                    max_objects: f.max_objects,
                    small: f.small,
                })
                .collect();
            Ok((
                BenchSource::Dataset { dataset_id: f.ds.id.clone(), split: Some(sp) },
                f.ds.name.clone(),
                f.ds.classes.clone(),
                pool,
            ))
        }
        BenchSource::LabelJob { job_id } => {
            let job = find_job(jobs, job_id)?;
            let (seed, classes) = (hash(&job.id), job.classes.len() as u32);
            let pool = (0..job.counts.labeled)
                .map(|i| {
                    let s = seed ^ i.wrapping_mul(0x9E37);
                    BenchImgSource {
                        id: (i + 1).to_string(),
                        file: format!("frame_{:04}.jpg", i + 1),
                        width: 640,
                        height: 480,
                        boxes: Scene::generate(s, classes, 8, false).boxes(640, 480),
                        seed: s,
                        classes,
                        max_objects: 8,
                        small: false,
                    }
                })
                .collect();
            Ok((
                BenchSource::LabelJob { job_id: job.id.clone() },
                job.name.clone(),
                job.classes.clone(),
                pool,
            ))
        }
    }
}

fn make_bench_fixture(
    (id, name, description, created): (String, String, String, String),
    (source, source_name, classes, images): (BenchSource, String, Vec<String>, Vec<BenchImgSource>),
    (plan, seed, source_tag): (BenchPlan, u64, Option<&str>),
) -> BenchFixture {
    let mut class_boxes = vec![0u64; classes.len()];
    for b in images.iter().flat_map(|im| &im.boxes) {
        if let Some(slot) = class_boxes.get_mut(b.class as usize) {
            *slot += 1;
        }
    }
    let fingerprint = fingerprint_of_source(seed, &classes, images.len(), source_tag, &plan);
    let bench = Bench {
        id,
        name,
        description,
        classes,
        created,
        source,
        source_name,
        images: images.len() as u64,
        boxes: class_boxes.iter().sum(),
        class_boxes,
        plan,
        seed,
        fingerprint,
        entries: 0,
        best: None,
        active: false,
    };
    BenchFixture { bench, images, entries: Vec::new(), loops: Vec::new(), loop_live: HashMap::new() }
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
    #[cfg(test)]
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

    pub fn list(&self, ctx: BenchCtx<'_>) -> ApiResult<Vec<Bench>> {
        self.with(ctx, |d, _, _| {
            let mut out: Vec<Bench> = d.benches.iter().map(snapshot_bench).collect();
            out.sort_by(|a, b| b.created.cmp(&a.created));
            Ok(out)
        })
    }

    pub fn get(&self, id: &str, ctx: BenchCtx<'_>) -> ApiResult<Bench> {
        self.with(ctx, |d, _, _| Ok(snapshot_bench(find_bench(&d.benches, id)?)))
    }

    pub fn create(&self, req: &CreateBench, ctx: BenchCtx<'_>) -> ApiResult<Bench> {
        let name = validate_bench_text(&req.name, &req.description)?;
        let max_images = req.max_images.unwrap_or(500);
        ensure!((1..=5000).contains(&max_images), bad("max_images must be between 1 and 5,000."));
        let plan = resolve_bench_plan(&req.plan)?;
        self.with(ctx, |d, _, now| {
            let (source, sname, classes, pool) = resolve_source(&req.source, ctx.0, &d.jobs, Split::Val)?;
            ensure!(!pool.is_empty(), err("invalid_dataset", "The chosen source has no images."));
            let sampled = sample_source(&pool, req.seed, max_images as usize);
            d.seq += 1;
            let id = format!("bn_{:012x}", hash(&format!("bn-{}-{name}", d.seq)) & 0xFFFF_FFFF_FFFF);
            let fx = make_bench_fixture(
                (id, name.into(), req.description.trim().into(), time::format(now)),
                (source, sname, classes, sampled),
                (plan, req.seed, None),
            );
            let out = fx.bench.clone();
            d.benches.insert(0, fx);
            Ok(out)
        })
    }

    pub fn create_generated(&self, req: &CreateGeneratedBench, ctx: BenchCtx<'_>) -> ApiResult<Bench> {
        let name = validate_bench_text(&req.name, &req.description)?;
        let spec = folo_bench::GeneratedSourceSpec {
            images: req.source.images,
            classes: req.source.classes.clone(),
            imgsz: req.source.imgsz,
            seed: req.source.seed,
            vary_aspect: req.source.vary_aspect,
        };
        let classes = spec.to_synthetic_config().map_err(bad)?.class_names().to_vec();
        let plan = resolve_bench_plan(&req.plan)?;
        let (nc, sname) = (classes.len() as u32, spec.display_name());
        const ASPECTS: [(u32, u32); 5] = [(1, 1), (4, 3), (3, 4), (16, 9), (3, 2)];
        let imgs: Vec<BenchImgSource> = (0..spec.images)
            .map(|i| {
                let (w, h) = if spec.vary_aspect {
                    let (aw, ah) = ASPECTS[(i as usize) % ASPECTS.len()];
                    if aw >= ah {
                        (spec.imgsz, ((spec.imgsz * ah) / aw).max(32))
                    } else {
                        (((spec.imgsz * aw) / ah).max(32), spec.imgsz)
                    }
                } else {
                    (spec.imgsz, spec.imgsz)
                };
                let s = spec.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (i as u64).wrapping_mul(0x517C_C1B7);
                let small = i % 20 == 0;
                BenchImgSource {
                    id: (i + 1).to_string(),
                    file: format!("{i:06}.jpg"),
                    width: w,
                    height: h,
                    boxes: Scene::generate(s, nc, 6, small).boxes(w, h),
                    seed: s,
                    classes: nc,
                    max_objects: 6,
                    small,
                }
            })
            .collect();
        self.with(ctx, |d, _, now| {
            d.seq += 1;
            let id = format!("bn_{:012x}", hash(&format!("bn-gen-{}-{name}", d.seq)) & 0xFFFF_FFFF_FFFF);
            let src = BenchSource::Dataset { dataset_id: GENERATED_BENCH_SOURCE_ID.into(), split: None };
            let fx = make_bench_fixture(
                (id, name.into(), req.description.trim().into(), time::format(now)),
                (src, sname.clone(), classes, imgs),
                (plan, spec.seed, Some(&sname)),
            );
            let out = fx.bench.clone();
            d.benches.insert(0, fx);
            Ok(out)
        })
    }

    pub fn update(&self, id: &str, req: &UpdateBench, ctx: BenchCtx<'_>) -> ApiResult<Bench> {
        self.with(ctx, |d, _, _| {
            let b = find_bench_mut(&mut d.benches, id)?;
            let plan = match &req.plan {
                Some(plan) => {
                    ensure!(
                        !b.entries.iter().any(|e| e.entry.status == BenchEntryStatus::Done || e.entry.status.is_active()),
                        err("bench_frozen", "The plan is fixed once an entry has finished or is running.")
                            .with_hint("Delete the finished entries and stop active ones, or make a new benchmark.")
                    );
                    Some(folo_bench::check_plan(plan).map_err(bad)?)
                }
                None => None,
            };
            ensure!(!req.name.as_ref().is_some_and(|n| n.trim().is_empty() || n.trim().len() > 100), bad("Name must be 1 to 100 characters."));
            ensure!(!req.description.as_ref().is_some_and(|d| d.len() > 4000), bad("Description must be at most 4,000 characters."));
            if let Some(name) = &req.name { b.bench.name = name.trim().into(); }
            if let Some(desc) = &req.description { b.bench.description = desc.trim().into(); }
            if let Some(checked) = plan {
                let tag = matches!(&b.bench.source, BenchSource::Dataset { dataset_id, split: None } if dataset_id == GENERATED_BENCH_SOURCE_ID)
                    .then_some(b.bench.source_name.as_str());
                b.bench.fingerprint = fingerprint_of_source(b.bench.seed, &b.bench.classes, b.images.len(), tag, &checked);
                b.bench.plan = checked;
            }
            Ok(snapshot_bench(b))
        })
    }

    pub fn delete(&self, id: &str, ctx: BenchCtx<'_>) -> ApiResult<()> {
        self.with(ctx, |d, _, _| {
            ensure!(
                !snapshot_bench(find_bench(&d.benches, id)?).active,
                err("bench_active", "Stop running entries and loops before deleting this benchmark.")
            );
            d.benches.retain(|x| x.bench.id != id);
            Ok(())
        })
    }

    pub fn design(&self, id: &str, req: &DesignBench, ctx: BenchCtx<'_>) -> ApiResult<BenchDesign> {
        self.with(ctx, |d, _, _| {
            let plan = propose_plan(&find_bench(&d.benches, id)?.bench, req);
            let usage = LabelUsage {
                calls: 1,
                input_tokens: 1_840,
                cached_input_tokens: 0,
                output_tokens: 420,
                cost_usd: (req.agent == LabelAgentId::Claude).then_some(0.0018),
            };
            Ok(BenchDesign { plan, usage })
        })
    }

    pub fn images(
        &self,
        id: &str,
        offset: u32,
        limit: u32,
        condition: Option<(&str, u8)>,
        ctx: BenchCtx<'_>,
    ) -> ApiResult<BenchImagePage> {
        let parsed = parse_cond_query(condition)?;
        self.with(ctx, |d, _, _| {
            let b = find_bench(&d.benches, id)?;
            let lim = if limit == 0 { 100 } else { limit.min(1000) } as usize;
            let images = b
                .images
                .iter()
                .skip(offset as usize)
                .take(lim)
                .map(|im| {
                    let boxes = match parsed {
                        Some((Condition::Distance, sev)) => {
                            distance_boxes(&im.boxes, im.width, im.height, sev)
                        }
                        _ => im.boxes.clone(),
                    };
                    im.to_bench_image(boxes)
                })
                .collect();
            Ok(BenchImagePage { total: b.images.len() as u64, images })
        })
    }

    pub fn image_pixels(
        &self,
        id: &str,
        image_id: &str,
        condition: Option<(&str, u8)>,
        thumb: Option<u32>,
        ctx: BenchCtx<'_>,
    ) -> ApiResult<ImageData> {
        let parsed = parse_cond_query(condition)?;
        let (bench_seed, src) = self.with(ctx, |d, _, _| {
            let b = find_bench(&d.benches, id)?;
            let im = b
                .images
                .iter()
                .find(|i| i.id == image_id)
                .cloned()
                .ok_or_else(|| err("image_not_found", format!("No image {image_id}")))?;
            Ok((b.bench.seed, im))
        })?;
        let (w, h, scale) = thumb_size(src.width, src.height, thumb);
        let cond_key = parsed.map_or((String::new(), 0), |(c, s)| (c.id().into(), s));
        let key = (id.into(), image_id.into(), cond_key.0, cond_key.1, w);
        if let Some((cw, ch, px)) = self.variant_cache.lock().unwrap().get(&key).cloned() {
            return Ok(ImageData::Rgba { width: cw, height: ch, pixels: px.to_vec() });
        }
        let rgba = src.scene().render(w, h);
        let pixels = match parsed {
            None => rgba,
            Some((cond, sev)) => {
                let rgb_raw: Vec<u8> =
                    rgba.as_chunks::<4>().0.iter().flat_map(|p| [p[0], p[1], p[2]]).collect();
                let rgb = image::RgbImage::from_raw(w, h, rgb_raw)
                    .ok_or_else(|| err("decode_failed", "Invalid scene dimensions"))?;
                let scaled_boxes = scale_boxes(&src.boxes, scale, 0.0, 0.0);
                let vseed = folo_bench::conditions::variant_seed(bench_seed, &src.id, cond, sev);
                let (out_rgb, _) = folo_bench::conditions::apply(cond, sev, &rgb, &scaled_boxes, vseed)
                    .map_err(|e| err("invalid_query", e.to_string()))?;
                out_rgb.as_raw().as_chunks::<3>().0.iter().flat_map(|p| [p[0], p[1], p[2], 255]).collect()
            }
        };
        let mut cache = self.variant_cache.lock().unwrap();
        if cache.len() > 400 {
            cache.clear();
        }
        cache.insert(key, (w, h, Arc::new(pixels.clone())));
        Ok(ImageData::Rgba { width: w, height: h, pixels })
    }
}
