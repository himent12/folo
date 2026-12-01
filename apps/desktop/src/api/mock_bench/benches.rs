//! A benchmark itself: listing, creating, editing and deleting benchmarks, and designing a plan for one.

use std::collections::HashMap;

use crate::api::mock::ensure;
use crate::api::time;
use crate::api::*;
use crate::synth::hash;

use super::images::{count_class_boxes, resolve_source, sample_source};
use super::{
    BenchCtx, BenchFixture, BenchImgSource, MockBench, bad, err, find_bench, find_bench_mut, snapshot_bench,
};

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

pub(super) fn make_bench_fixture(
    (id, name, description, created): (String, String, String, String),
    (source, source_name, classes, images): (BenchSource, String, Vec<String>, Vec<BenchImgSource>),
    (plan, seed, source_tag): (BenchPlan, u64, Option<&str>),
) -> BenchFixture {
    let class_boxes = count_class_boxes(&images, classes.len());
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
                    boxes: crate::synth::Scene::generate(s, nc, 6, small).boxes(w, h),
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
            if let Some(name) = &req.name {
                b.bench.name = name.trim().into();
            }
            if let Some(desc) = &req.description {
                b.bench.description = desc.trim().into();
            }
            if let Some(checked) = plan {
                let tag = matches!(
                    &b.bench.source,
                    BenchSource::Dataset { dataset_id, split: None } if dataset_id == GENERATED_BENCH_SOURCE_ID
                )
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
}

pub(super) fn plan_passes(plan: &BenchPlan) -> usize {
    plan.conditions.iter().map(|c| c.severities.len()).sum()
}

pub(super) fn fingerprint_of(seed: u64, classes: &[String], images: usize, plan: &BenchPlan) -> String {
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

pub(super) fn propose_plan(bench: &Bench, req: &DesignBench) -> BenchPlan {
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
