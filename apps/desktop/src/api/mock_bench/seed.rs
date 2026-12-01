//! The demo's benchmarks, labeling agents and jobs, made once on first use.

use crate::api::mock::{DatasetFixture, MOCK_NOW};
use crate::api::time;
use crate::api::*;

use super::benches::{fingerprint_of, make_bench_fixture, plan_passes, propose_plan};
use super::images::{resolve_source, sample_source};
use super::live::pass_at;
use super::scoring::done_entry;
use super::{BenchFixture, EntryFixture, EntrySkill, MockBenchData, empty_generation, new_entry};

fn h(hours: f64) -> i64 {
    MOCK_NOW - (hours * 3600.0) as i64
}

fn mc(id: &str, arch: &str) -> BenchContestant {
    let params = if arch == "folo-s" { 9_420_000 } else { 2_630_000 };
    BenchContestant::Model { model_id: id.into(), arch: arch.into(), params, imgsz: 640 }
}

fn spd(ms: f32) -> Option<BenchSpeed> {
    (ms > 0.0).then(|| BenchSpeed { device: "gpu:0".into(), ms_per_image: ms })
}

fn seed_bench(
    (id, name, desc): (&str, &str, &str),
    (ds, max, hrs): (&str, usize, f64),
    dss: &[DatasetFixture],
    jobs: &[LabelJob],
) -> BenchFixture {
    let src = BenchSource::Dataset { dataset_id: ds.into(), split: Some(Split::Val) };
    let (_, sname, cls, pool) = resolve_source(&src, dss, jobs, Split::Val).unwrap();
    let imgs = sample_source(&pool, 0, max);
    make_bench_fixture(
        (id.into(), name.into(), desc.into(), time::format(h(hrs))),
        (src, sname, cls, imgs),
        (folo_bench::default_plan(), 0, None),
    )
}

fn gen_from(
    g: u32,
    ef: &EntryFixture,
    labels: Option<BenchLabels>,
    run: Option<&str>,
    mid: &str,
) -> BenchGeneration {
    BenchGeneration {
        generation: g,
        labels,
        run_id: run.map(Into::into),
        model_id: Some(mid.into()),
        model_name: Some(ef.entry.name.clone()),
        entry_id: Some(ef.entry.id.clone()),
        score: ef.entry.score.as_ref().map(|s| s.total),
        map50_95: ef.entry.map50_95,
        ci95: ef.entry.ci95,
    }
}

fn mk_labels(threshold: f32, images: u64, labeled_images: u64, boxes: u64, ds: &str) -> BenchLabels {
    BenchLabels { threshold, images, labeled_images, boxes, excluded: 0, dataset_id: ds.into() }
}

type LoopHead<'a> = (&'a str, &'a str, &'a str, BenchLoopStatus, Option<BenchLoopPhase>, f64, Option<f64>);
type LoopCfg<'a> = (&'a str, &'a str, u32, (&'a str, u32, u32));

fn mk_loop(
    (id, bench_id, name, status, phase, created_h, finished_h): LoopHead<'_>,
    (teacher, pool_ds, gens, (arch, epochs, imgsz)): LoopCfg<'_>,
    generations: Vec<BenchGeneration>,
    verdict: Option<BenchLoopVerdict>,
    err: Option<(&str, &str)>,
) -> BenchLoop {
    let student = BenchStudent {
        arch: Some(arch.into()),
        epochs: Some(epochs),
        imgsz: Some(imgsz),
        batch: Some(16),
        device: Some("auto".into()),
        weights: None,
        seed: 0,
    };
    BenchLoop {
        id: id.into(),
        bench_id: bench_id.into(),
        name: name.into(),
        status,
        phase,
        created: time::format(h(created_h)),
        finished: finished_h.map(|fh| time::format(h(fh))),
        config: StartBenchLoop {
            name: Some(name.into()),
            teacher: teacher.into(),
            pool: BenchSource::Dataset { dataset_id: pool_ds.into(), split: Some(Split::Train) },
            generations: Some(gens),
            min_confidence: None,
            student,
        },
        generations,
        verdict,
        error: err.map(|(e, _)| e.into()),
        hint: err.map(|(_, hi)| hi.into()),
    }
}

pub(super) fn seed_data(datasets: &[DatasetFixture], models: &[Model]) -> MockBenchData {
    use LabelAgentId as Id;
    use LabelEffort as Eff;
    let claude_m = &[("sonnet", "Sonnet", false), ("haiku", "Haiku", false), ("opus", "Opus", false)][..];
    let codex_m = &[("o3", "o3", true), ("codex-mini", "codex-mini", true)][..];
    let agy_m = &[
        ("gemini-4-neon", "Gemini 4 Neon", false),
        ("gemini-4-hydrogen", "Gemini 4 Hydrogen", false),
        ("gemini-4-carbon", "Gemini 4 Carbon", false),
        ("gemini-4-argon", "Gemini 4 Argon", false),
        ("gemini-3.8-flash", "Gemini 3.8 Flash", false),
    ][..];
    let agents = [
        (Id::Claude, "Claude Code", "2.1.30", claude_m, Some("sonnet"), Eff::Medium, false),
        (Id::Codex, "Codex", "0.42.0", codex_m, Some("o3"), Eff::Medium, true),
        (Id::Antigravity, "Antigravity", "1.5.13", agy_m, None, Eff::Low, false),
    ]
    .into_iter()
    .map(|(id, name, ver, list, def, default_effort, fast)| LabelAgent {
        id,
        name: name.into(),
        available: true,
        version: Some(ver.into()),
        models: list.iter().map(|&(i, l, f)| LabelModel { id: i.into(), label: l.into(), fast: f }).collect(),
        default_model: def.map(Into::into),
        default_effort,
        fast,
        hint: None,
    })
    .collect();

    let mut jobs = vec![LabelJob {
        id: "lb_4f10".into(),
        name: "line-rejects".into(),
        classes: ["circle", "square", "triangle"].into_iter().map(Into::into).collect(),
        instructions: "Shapes on the reject chute under uneven LEDs.".into(),
        created: time::format(h(48.0)),
        status: LabelJobStatus::Idle,
        counts: LabelCounts { images: 140, pending: 20, labeled: 120, failed: 0, boxes: 492 },
        run: None,
        usage: LabelUsage {
            calls: 30,
            input_tokens: 48_000,
            cached_input_tokens: 0,
            output_tokens: 7_200,
            cost_usd: Some(0.084),
        },
        dataset_id: None,
    }];
    let (label_images, label_logs) = super::label::seed_default_label_data(&mut jobs);
    let label_img_seq = label_images.iter().map(|(k, v)| (k.clone(), v.len() as u64)).collect();
    let mspec = |mid: &str, arch: &str| match models.iter().find(|m| m.id == mid) {
        Some(m) => BenchContestant::Model {
            model_id: m.id.clone(),
            arch: m.arch.as_str().into(),
            params: m.params,
            imgsz: m.imgsz,
        },
        None => mc(mid, arch),
    };
    let b1 = seed_shapes_hard(datasets, &jobs, &mspec);
    let b2 = seed_shapes(datasets, &jobs, &mspec);
    let d3 = "Sorting tray camera under warm low-wattage LEDs: shadows at the rim and occasional motion blur when the tray indexes.";
    let b3 = seed_bench(("bn_7a04", "Night-shift tray", d3), ("ds_c07a", 60, 1.5), datasets, &jobs);
    MockBenchData {
        seq: 100,
        benches: vec![b3, b1, b2],
        agents,
        jobs,
        label_images,
        label_img_seq,
        label_logs,
    }
}

fn seed_shapes_hard(
    dss: &[DatasetFixture],
    jobs: &[LabelJob],
    m: &dyn Fn(&str, &str) -> BenchContestant,
) -> BenchFixture {
    let desc = "Overhead inspection camera over mixed shapes: clutter, overlapping parts, motion smear on fast belts and dim corners at night shift.";
    let mut fx = seed_bench(("bn_3c90", "Shapes-hard val", desc), ("ds_3b91", 500, 26.0), dss, jobs);
    fx.bench.active = true;
    let dreq = DesignBench {
        agent: LabelAgentId::Claude,
        model: Some("sonnet".into()),
        effort: Some(LabelEffort::Medium),
        note: "night shift".into(),
    };
    fx.bench.plan = propose_plan(&fx.bench, &dreq);
    fx.bench.fingerprint = fingerprint_of(fx.bench.seed, &fx.bench.classes, fx.images.len(), &fx.bench.plan);

    let (ext, fs, fn_) = (BenchContestant::External, "folo-s", "folo-n");
    let [e1_lead, e1_onnx, e1_crowd, e1_part] = [
        ("be_3c01", "shapes-hard-s-best", m("m_44c0", fs), (22., 54), [0.624, 0.86, 0.038, 0.81, 0.58], 4.1),
        ("be_3c02", "shapes-hard-s.onnx", ext, (20., 40), [0.622, 0.87, 0.040, 0.81, 0.57], 0.0),
        (
            "be_3c03",
            "shapes-crowded-s-best",
            m("m_7c11", fs),
            (18., 52),
            [0.553, 0.94, 0.052, 0.78, 0.46],
            4.2,
        ),
        ("be_3c04", "shapes-n-best", m("m_31aa", fn_), (15., 28), [0.432, 0.98, 0.061, 0.76, 0.31], 2.3),
    ]
    .map(|(id, n, c, (hrs, dur), sk, ms)| {
        done_entry(&fx, id, n, c, (h(hrs), dur), sk, |e| {
            e.speed = spd(ms);
            if id == "be_3c04" {
                e.missing_classes = vec!["star".into(), "hexagon".into()];
            }
        })
    });
    let agent = |agent, model: &str| BenchContestant::Agent {
        agent,
        model: Some(model.into()),
        effort: LabelEffort::Medium,
    };
    let e1_agent = done_entry(
        &fx,
        "be_3c05",
        "Claude Code (sonnet)",
        agent(LabelAgentId::Claude, "sonnet"),
        (h(12.), 95),
        [0.492, 1., 0., 0.75, 0.34],
        |e| {
            (e.images, e.conditions, e.scored) = (48, false, false);
            e.usage = Some(LabelUsage {
                calls: 12,
                input_tokens: 19_400,
                cached_input_tokens: 0,
                output_tokens: 3_120,
                cost_usd: Some(0.031),
            });
        },
    );

    let mut failed = new_entry(
        "be_3c06".into(),
        &fx.bench,
        "Codex (o3)".into(),
        agent(LabelAgentId::Codex, "o3"),
        time::format(h(6.)),
    );
    (failed.status, failed.finished, failed.images, failed.conditions, failed.scored) =
        (BenchEntryStatus::Failed, Some(time::format(h(5.98))), 48, false, false);
    failed.progress.total = 48;
    failed.error = Some("codex exited with status 1: not signed in.".into());
    failed.hint = Some("Run `codex login` on the server's machine, then add the entry again.".into());
    let e1_failed = EntryFixture::new(failed, EntrySkill::new(0.4, 1.0, 0.0, 0.7, 0.0));

    let run_total = fx.images.len() as u64 * (1 + plan_passes(&fx.bench.plan) as u64);
    let run_done = (run_total as f64 * 0.56) as u64;
    let (r_cond, r_sev) = pass_at(&fx.bench.plan, fx.images.len() as u64, true, run_done);
    let mut running = new_entry(
        "be_3c07".into(),
        &fx.bench,
        "shapes-hard-s-f16".into(),
        mc("m_44c0", fs),
        time::format(h(0.02)),
    );
    running.progress = BenchProgress { done: run_done, total: run_total, condition: r_cond, severity: r_sev };
    running.speed = spd(2.9);
    let e1_running = EntryFixture {
        live: Some((run_done, 0.0)),
        ..EntryFixture::new(running, EntrySkill::new(0.623, 0.86, 0.039, 0.81, 0.58))
    };

    let g1 = BenchGeneration {
        labels: Some(mk_labels(0.56, 3200, 2940, 14_820, "ds_3b91")),
        run_id: Some("run_a19f".into()),
        ..empty_generation(1)
    };
    use {BenchLoopPhase as LP, BenchLoopStatus as LS};
    fx.loops = vec![mk_loop(
        ("bl_3c10", &fx.bench.id, "shapes-hard-s-best loop", LS::Running, Some(LP::Training), 0.6, None),
        ("m_44c0", "ds_3b91", 2, ("folo-m", 40, 640)),
        vec![gen_from(0, &e1_lead, None, Some("run_52e8"), "m_44c0"), g1],
        None,
        None,
    )];
    fx.entries = vec![e1_lead, e1_onnx, e1_crowd, e1_part, e1_agent, e1_failed, e1_running];
    fx
}

fn seed_shapes(
    dss: &[DatasetFixture],
    jobs: &[LabelJob],
    m: &dyn Fn(&str, &str) -> BenchContestant,
) -> BenchFixture {
    let desc = "Coloured shapes on textured backgrounds: held-out validation split grading clean accuracy, robustness and multi-generation self-labeling.";
    let mut fx = seed_bench(("bn_5e12", "Shapes val", desc), ("ds_8f2c", 200, 160.0), dss, jobs);
    let (fs, fn_) = ("folo-s", "folo-n");
    let row = |id, n: &str, c, t: (f64, i64), sk, ms| {
        done_entry(&fx, id, n, c, (h(t.0), t.1), sk, |e| e.speed = spd(ms))
    };
    let n0 =
        row("be_5a10", "shapes-n-best", m("m_31aa", fn_), (140., 24), [0.781, 0.88, 0.035, 0.83, 0.69], 2.3);
    let lg = |k| format!("shapes-n-best loop gen {k}-best");
    let n1 = row("be_5a11", &lg(1), mc("m_5a11", fs), (138., 32), [0.808, 0.86, 0.033, 0.84, 0.72], 4.1);
    let n2 = row("be_5a12", &lg(2), mc("m_5a12", fs), (136., 32), [0.829, 0.85, 0.031, 0.85, 0.75], 4.1);
    let n3 = row("be_5a13", &lg(3), mc("m_5a13", fs), (134., 32), [0.846, 0.84, 0.030, 0.86, 0.77], 4.1);
    let s0 =
        row("be_5a20", "shapes-n-f16", m("m_31ab", fn_), (100., 19), [0.780, 0.88, 0.036, 0.83, 0.68], 1.7);
    let s1n = "shapes-n-f16 loop gen 1-best";
    let s1 = row("be_5a21", s1n, mc("m_5a21", fn_), (98., 24), [0.786, 0.88, 0.035, 0.83, 0.69], 2.3);
    let weak = row(
        "be_5a30",
        "shapes-mini-n-last",
        m("m_90d2", fn_),
        (60., 18),
        [0.242, 1.18, 0.14, 0.70, 0.0],
        1.4,
    );

    let lbl = |th, l, b| Some(mk_labels(th, 800, l, b, "ds_8f2c"));
    let bid = &fx.bench.id;
    let weak_err = (
        "shapes-mini-n-last never reaches 90% precision on at least 10 labels on this benchmark, so its entry found no threshold.",
        "Start a loop with a stronger teacher, or set a minimum confidence explicitly.",
    );
    fx.loops = vec![
        mk_loop(
            ("bl_5l01", bid, "shapes-n-best loop", BenchLoopStatus::Done, None, 139.5, Some(133.8)),
            ("m_31aa", "ds_8f2c", 3, (fs, 30, 640)),
            vec![
                gen_from(0, &n0, None, Some("run_7d1e"), "m_31aa"),
                gen_from(1, &n1, lbl(0.53, 756, 2_890), None, "m_5a11"),
                gen_from(2, &n2, lbl(0.51, 772, 3_010), None, "m_5a12"),
                gen_from(3, &n3, lbl(0.50, 781, 3_094), None, "m_5a13"),
            ],
            Some(BenchLoopVerdict::Improved),
            None,
        ),
        mk_loop(
            ("bl_5l02", bid, "shapes-n-f16 loop", BenchLoopStatus::Done, None, 99.5, Some(97.8)),
            ("m_31ab", "ds_8f2c", 1, (fn_, 30, 640)),
            vec![
                gen_from(0, &s0, None, Some("run_7d1e"), "m_31ab"),
                gen_from(1, &s1, lbl(0.53, 752, 2_860), None, "m_5a21"),
            ],
            Some(BenchLoopVerdict::Held),
            None,
        ),
        mk_loop(
            ("bl_5l03", bid, "shapes-mini-n-last loop", BenchLoopStatus::Failed, None, 58.0, Some(57.95)),
            ("m_90d2", "ds_8f2c", 1, (fn_, 30, 320)),
            vec![gen_from(0, &weak, None, Some("run_1a2b"), "m_90d2"), empty_generation(1)],
            None,
            Some(weak_err),
        ),
    ];
    fx.entries = vec![n3, n2, n1, n0, s1, s0, weak];
    fx
}
