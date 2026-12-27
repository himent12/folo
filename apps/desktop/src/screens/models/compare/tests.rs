//! Deterministic unit and headless UI tests for side-by-side Model Compare (`Route::ModelCompare`)
//! and CSV / Markdown comparison export.

use super::data::same_eval_set_with_evals;
use super::evaluation::Evaluation;
use super::*;
use crate::api::mock::MockBackend;
use crate::api::{Arch, Backend, ClassMetrics, Head, Model, ModelEval, ModelMetrics, ModelSource, Split};
use crate::app::test_helpers::AppHarness;
use crate::arch::ModelArch;
use crate::store::{Load, Store};

#[test]
fn compact_picker_titles_distinguish_run_checkpoints_without_renaming_files() {
    let name = "sweep comparison acceptance";
    let mut best = sample_model("m_44c0", &format!("{name}-best"), Arch::N, 0.5, 0.7);
    best.run_id = Some("run_44c0".into());
    let mut last = Model { id: "m_44c0-last".into(), name: format!("{name}-last"), ..best.clone() };
    let demo_last = Model { id: "m_90d2".into(), name: "shapes-mini-n-last".into(), ..best.clone() };
    let legacy_source = Model { source: None, ..best.clone() };
    let empty_best = Model { name: "-best".into(), ..best.clone() };
    let empty_last = Model { name: "-last".into(), ..best.clone() };
    assert_eq!(picker_title(&best, false), format!("Best · {name}"));
    assert_eq!(picker_title(&last, false), format!("Last · {name}"));
    assert_eq!(picker_title(&demo_last, false), "Last · shapes-mini-n");
    assert_eq!(picker_title(&legacy_source, false), format!("Best · {name}"));
    assert_eq!(picker_title(&empty_best, false), "-best");
    assert_eq!(picker_title(&empty_last, false), "-last");
    assert_eq!(picker_title(&best, true), format!("Best · m_44c0 · {name}"));
    assert_eq!(picker_title(&last, true), format!("Last · m_44c0-last · {name}"));
    last.source = Some(ModelSource::File);
    assert_eq!(picker_title(&last, false), last.name);
    assert_eq!(picker_title(&last, true), format!("{} · {}", last.id, last.name));
    last.source = Some(ModelSource::Published);
    assert_eq!(picker_title(&last, false), last.name);
    best.run_id = None;
    assert_eq!(picker_title(&best, false), best.name);
    best.run_id = Some("run_44c0".into());
    best.name = "user supplied name".into();
    assert_eq!(picker_title(&best, false), best.name);

    // Distinct raw names that format to the same compact trigger title disambiguate with IDs.
    let mut run_ckpt = sample_model("m_run", "shapes-best", Arch::N, 0.5, 0.7);
    run_ckpt.run_id = Some("run_1".into());
    let mut imported = sample_model("m_file", "Best · shapes", Arch::N, 0.5, 0.7);
    imported.source = Some(ModelSource::File);
    let models = [run_ckpt, imported];
    let triggers = compact_trigger_titles(&models);
    assert_eq!(triggers["m_run"].as_ref(), "Best · m_run · shapes");
    assert_eq!(triggers["m_file"].as_ref(), "m_file · Best · shapes");
}

fn sample_model(id: &str, name: &str, arch: Arch, map50_95: f32, map50: f32) -> Model {
    let base = MockBackend::new(4200, true).models().unwrap().remove(0);
    Model {
        id: id.into(),
        name: name.into(),
        arch,
        imgsz: 640,
        classes: vec!["circle".into(), "square".into()],
        run_id: None,
        metrics: Some(ModelMetrics {
            map50,
            map50_95,
            precision: 0.90,
            recall: 0.85,
            best_f1_conf: Some(0.32),
        }),
        head: Head::O2m,
        source: None,
        ..base
    }
}

fn reported(mut report: ModelEval, id: &str, revision: &str) -> Evaluation {
    report.dataset_id = Some(id.into());
    report.dataset_name = Some("shapes".into());
    report.split = Some(Split::Val);
    report.split_fallback = None;
    Evaluation { report, revision: Some(revision.into()) }
}

fn sample_eval(pairs: &[(u32, f32, f32)]) -> ModelEval {
    let api = MockBackend::new(4200, true);
    let mid = api.models().unwrap()[0].id.clone();
    ModelEval {
        per_class: pairs
            .iter()
            .map(|&(class, map50_95, map50)| ClassMetrics {
                class,
                map50,
                map50_95,
                precision: 0.9,
                recall: 0.85,
            })
            .collect(),
        dataset_id: None,
        dataset_name: None,
        split: None,
        ..api.model_eval(&mid).unwrap()
    }
}

#[test]
fn csv_markdown_exports_and_eval_provenance_rules() {
    // Tied cutoff with zero precision/recall is omitted.
    let mut zero = sample_model("m_zero", "untrained", Arch::N, 0., 0.);
    let zm = zero.metrics.as_mut().unwrap();
    (zm.best_f1_conf, zm.precision, zm.recall) = (Some(1.), 0., 0.);
    let (_, get_conf, ..) = data::SUMMARY_METRICS.iter().find(|row| row.0 == "Best F1 conf").unwrap();
    assert_eq!(get_conf(&zero), None);

    // CSV: RFC 4180 CRLF, uniform columns, signed deltas, formula neutralization, and mixed-set caveat.
    let mut a = sample_model("m_a", "=CMD(\"calc\")", Arch::N, 0.700, 0.900);
    a.classes = vec!["=circle".into(), "square".into()];
    let mut b = sample_model("m_b", "folo2-n-best", Arch::N, 0.742, 0.915);
    (b.head, b.classes) = (Head::O2o, vec!["=circle".into(), "square".into(), "star".into()]);
    let ea = sample_eval(&[(0, 0.650, 0.880), (1, 0.750, 0.920)]);
    let eb = sample_eval(&[(0, 0.700, 0.910), (1, 0.730, 0.900), (2, 0.600, 0.800)]);
    let archs = [ModelArch::v1(Arch::N), ModelArch::v2(Arch::N)];
    let api = MockBackend::new(4200, true);
    let mut store = Store::new(std::sync::Arc::new(MockBackend::new(4200, true)));
    (store.runs, store.datasets) = (Load::Ready(api.runs().unwrap()), Load::Ready(api.datasets().unwrap()));
    let run = store
        .runs
        .ready()
        .unwrap()
        .iter()
        .find(|r| store.dataset_summary(&r.config.dataset_id).is_some_and(|d| d.splits.val > 0))
        .unwrap();
    a.run_id = Some(run.id.clone());
    b.run_id.clone_from(&a.run_id);
    let ea = reported(ea, &run.config.dataset_id, "r1");
    let mut eb = reported(eb, &run.config.dataset_id, "r1");
    let build = |peer: &Evaluation| Comparison::from_evaluations(&store, &[&a, &b], &[Some(&ea), Some(peer)]);
    let csv = build_model_compare_csv(&[&a, &b], &archs, &build(&eb));
    assert!(
        csv.contains("\r\n")
            && !csv.contains("Evaluation caveat")
            && csv.lines().next().unwrap().contains("'=CMD(")
    );
    for needle in [
        "summary,Model ID,m_a,m_b,",
        "per_class_ap50_95,'=circle,0.65,0.7,",
        "per_class_ap50_95,square,0.75,0.73,",
        "per_class_ap50_95,star,,0.6,",
        "summary,Architecture,folo-n,folo2-n,",
        "summary,mAP50-95,0.7,0.742,",
    ] {
        assert!(csv.contains(needle), "missing {needle:?}");
    }
    assert!(csv.contains(&format!("summary,mAP50-95,0.7,0.742,{}\r\n", 0.742_f32 - 0.7)));
    assert!(csv.contains(&format!("per_class_ap50_95,square,0.75,0.73,{}\r\n", 0.73_f32 - 0.75)));
    assert!(csv.contains("split unverified"));
    eb.revision = Some("r2".into());
    let mixed_csv = build_model_compare_csv(&[&a, &b], &archs, &build(&eb));
    assert!(mixed_csv.contains("per_class_ap50_95,'=circle,0.65,0.7,\r\n"));
    assert!(!mixed_csv.contains("0.65,0.7,0.05"));
    // A comma inside the note belongs to its quoted cell. Both remaining cells stay blank.
    assert!(mixed_csv.lines().any(|line| {
        line == r#"summary,Evaluation caveat,"Per-class differences require the same dataset revision, split and image count.",,"#
    }));

    // Markdown escaping & tables.
    let mut ma = sample_model("m_a", "base | [v1](http://x)", Arch::S, 0.624, 0.874);
    let mut mb = sample_model("m_b", "cand\nv2_`test`", Arch::S, 0.660, 0.900);
    ma.classes = vec!["part [left](right) | *a*".into()];
    mb.classes = ma.classes.clone();
    let (ema, emb) = (sample_eval(&[(0, 0.624, 0.874)]), sample_eval(&[(0, 0.660, 0.900)]));
    let md = build_model_compare_markdown(
        &[&ma, &mb],
        &[ModelArch::v1(Arch::S), ModelArch::v2(Arch::S)],
        &Comparison::from_evaluations(
            &store,
            &[&ma, &mb],
            &[Some(&reported(ema, "a", "r1")), Some(&reported(emb, "b", "r1"))],
        ),
    );
    for needle in [
        "base \\| \\[v1\\]\\(http://x\\)",
        "cand v2\\_\\`test\\`",
        "part \\[left\\]\\(right\\) \\| \\*a\\*",
        "different datasets",
        "| Model ID | m\\_a | m\\_b | — |",
        "| mAP50-95 | 0.624 | 0.660 | +0.036 |",
    ] {
        assert!(md.contains(needle), "missing {needle:?}");
    }

    // Eval provenance split labels and mixed-source caveat.
    use crate::screens::models::groups::eval_set_with_report;
    let (mut ra, mut rb) = (
        sample_model("m_run_a", "run-a", Arch::N, 0.70, 0.90),
        sample_model("m_run_b", "run-b", Arch::N, 0.75, 0.92),
    );
    (ra.run_id, rb.run_id) = (Some("run_a".into()), Some("run_b".into()));
    let with_ds = |mut e: ModelEval, split: Split| {
        (e.dataset_id, e.dataset_name, e.split) =
            (Some("ds_8f2c".into()), Some("shapes".into()), Some(split));
        e
    };
    let (mut era, erb) = (
        with_ds(sample_eval(&[(0, 0.70, 0.90)]), Split::Train),
        with_ds(sample_eval(&[(0, 0.75, 0.92)]), Split::Val),
    );
    assert_eq!(
        (
            eval_set_with_report(&store, &ra, Some(&era)).label.as_str(),
            eval_set_with_report(&store, &rb, Some(&erb)).label.as_str()
        ),
        ("Training split of shapes", "Validation split of shapes")
    );
    assert!(!same_eval_set_with_evals(&store, &[&ra, &rb], &[Some(&era), Some(&erb)]));
    era.split = Some(Split::Val);
    assert!(same_eval_set_with_evals(&store, &[&ra, &rb], &[Some(&era), Some(&erb)]));
    let imp = sample_model("m_imp", "imported", Arch::N, 0.80, 0.95);
    let pub_m = Model {
        source: Some(ModelSource::Published),
        ..sample_model("m_pub", "folo-n", Arch::N, 0.82, 0.96)
    };
    assert!(!eval_set_with_report(&store, &imp, Some(&erb)).ranked);
    assert_eq!(eval_set_with_report(&store, &pub_m, Some(&erb)).label, "Published weights · split unknown");
    assert!(!same_eval_set_with_evals(&store, &[&rb, &imp], &[Some(&erb), Some(&erb)]));
}

#[test]
fn model_compare_screen_opens_switches_baseline_and_copies_csv_and_markdown() {
    let mut h = AppHarness::open();
    h.drive_settle(|this, w, cx| this.open_model_compare(Some("m_7c12".into()), w, cx));
    h.assert_keys(&["model-cmp-copy-csv", "model-cmp-save-csv", "model-cmp-copy-md", "model-cmp-save-md"]);
    h.focus("model-cmp-ap");
    h.press_settle("right");
    h.check(|t| t.model_compare.ap50);
    let initial = h.read(|t| t.model_compare.ids.clone());
    h.press_settle("b");
    h.check(|t| t.model_compare.ids[0] == initial[1]);
    h.assert_focused(&format!("model-cmp-open-{}", initial[1]));
    h.press_settle("b");
    h.act(|this, cx| {
        assert_eq!(
            (this.route.clone(), this.model_compare.ids.first().map(String::as_str)),
            (Route::ModelCompare, Some("m_7c12"))
        );
        this.export_model_compare(false, false, cx);
        let csv = cx.read_from_clipboard().and_then(|c| c.text()).unwrap_or_default();
        assert!(csv.contains("summary,Architecture,folo2-n,") && csv.contains("per_class_ap50_95,"));
        this.export_model_compare(true, false, cx);
        let md = cx.read_from_clipboard().and_then(|c| c.text()).unwrap_or_default();
        assert!(
            md.contains("## Saved metrics") && md.contains("## Per-class AP50-95") && md.contains("folo2-n")
        );
        let cand = this.model_compare.ids[1].clone();
        this.model_compare_make_baseline(&cand, cx);
        assert_eq!(this.model_compare.ids[0], cand);
    });
}

#[test]
fn class_identity_and_revision_checks_are_pairwise_across_reordered_sparse_reports() {
    let store = Store::new(std::sync::Arc::new(MockBackend::new(4200, true)));
    let a = sample_model("m_a", "same", Arch::N, 0.6, 0.8);
    let mut b = sample_model("m_b", "same", Arch::N, 0.7, 0.9);
    b.classes.reverse();
    let mut c = sample_model("m_c", "other", Arch::N, 0.7, 0.8);
    c.classes = vec!["circle".into(), "circle".into(), " ".into()];
    let base = reported(sample_eval(&[(0, 0.3, 0.5)]), "ds", "v1");
    let mut peer = reported(sample_eval(&[(1, 0.6, 0.7)]), "ds", "v1");
    let ambiguous = reported(sample_eval(&[(0, 0.9, 0.9), (2, 0.1, 0.1), (8, 0.3, 0.3)]), "ds", "v1");
    let different = reported(sample_eval(&[(0, 0.7, 0.8)]), "other", "v1");
    let d = sample_model("m_d", "different", Arch::N, 0.5, 0.6);
    let models = [&a, &b, &c, &d];
    let table = |other: &Evaluation| {
        Comparison::from_evaluations(
            &store,
            &models,
            &[Some(&base), Some(other), Some(&ambiguous), Some(&different)],
        )
    };
    let selected = table(&peer);
    assert_eq!(selected.rows.len(), 1);
    assert_eq!(selected.rows[0].name, "circle");
    assert_eq!(selected.rows[0].cells, vec![Some((0.3, 0.5)), Some((0.6, 0.7)), None, Some((0.7, 0.8))]);
    assert_eq!(selected.comparable, [true, true, true, false]);
    assert!(selected.warnings.iter().any(|m| m.contains("duplicate")));
    let archs = [ModelArch::v1(Arch::N); 4];
    let csv = build_model_compare_csv(&models, &archs, &selected);
    assert!(csv.contains(&format!("per_class_ap50,circle,0.5,0.7,{},,,0.8,\r\n", 0.7_f32 - 0.5)));
    let md = build_model_compare_markdown(&models, &archs, &selected);
    assert!(md.contains("| circle | 0.300 | 0.600 | +0.300 | — | — | 0.700 | — |"));
    let mut named = vec![a.clone(), b.clone()];
    disambiguate(&mut named, &[a.clone(), b.clone()]);
    assert_eq!(named[1].name, "m_b · same");
    peer.report.images += 1;
    assert!(!table(&peer).comparable[1]);
    peer.report.images -= 1;
    peer.report.split = Some(Split::Train);
    assert!(!table(&peer).comparable[1]);
    peer.report.split = Some(Split::Val);
    peer.revision = None;
    assert!(!table(&peer).comparable[1]);
    peer.report.per_class.push(peer.report.per_class[0]);
    assert_eq!(table(&peer).rows[0].cells[1], None);
}

/// Manual acceptance on a local CPU server with two distinct runs on separate datasets,
/// including two checkpoints from one of those runs. No writes to the server.
#[test]
#[ignore = "needs a local server with matching and mixed checkpoints"]
fn live_comparison_snapshot() {
    use crate::api::http::HttpBackend;
    use crate::theme::Mode;
    let url = std::env::var("FOLO_COMPARE_TEST_SERVER").expect("set FOLO_COMPARE_TEST_SERVER");
    let api = std::sync::Arc::new(HttpBackend::new(&url));
    let runs = api.runs().unwrap();
    let models = api.models().unwrap();
    let dataset = |m: &Model| {
        runs.iter().find(|r| Some(&r.id) == m.run_id.as_ref()).map(|r| r.config.dataset_id.clone())
    };
    let a = models
        .iter()
        .find(|m| dataset(m).is_some() && models.iter().any(|n| m.id != n.id && dataset(m) == dataset(n)))
        .unwrap();
    let b = models.iter().find(|n| a.id != n.id && dataset(a) == dataset(n)).unwrap();
    let c = models.iter().find(|n| dataset(n).is_some() && dataset(a) != dataset(n)).unwrap();
    let mut h = AppHarness::open_live(api, 1440., 1000., Mode::Dark);
    h.drive_settle(|app, w, cx| {
        app.model_compare.ids = vec![a.id.clone(), b.id.clone()];
        app.open_model_compare(None, w, cx);
    });
    h.check(|app| app.model_compare_export_inputs().unwrap().comparison.comparable == [true, true]);
    h.capture_live("compare-verified");
    h.act_settle(|app, cx| app.model_compare_add(c.id.clone(), cx));
    h.check(|app| {
        let input = app.model_compare_export_inputs().unwrap();
        !input.comparison.rows.is_empty() && input.comparison.comparable == [true, true, false]
    });
    h.focus("model-cmp-ap");
    h.press_settle("right");
    h.check(|app| app.model_compare.ap50);
    let bottom = h.scroll_page_to_bottom();
    h.capture_live("compare-mixed");
    h.press_settle("b");
    h.assert_focused(&format!("model-cmp-open-{}", b.id));
    h.check(|app| bottom == 0. || f32::from(app.page_scroll.offset().y) > bottom);
    h.capture_live("compare-rotated");
    h.act(|app, cx| {
        assert_eq!(app.model_compare.ids[0], b.id);
        for md in [false, true] {
            app.export_model_compare(md, false, cx);
            let report = cx.read_from_clipboard().and_then(|s| s.text()).unwrap();
            if let Some(dir) = std::env::var_os("FOLO_DESKTOP_QA_DIR") {
                let file = if md { "comparison.md" } else { "comparison.csv" };
                std::fs::write(std::path::PathBuf::from(dir).join(file), &report).unwrap();
            }
            assert!(report.contains("same dataset revision"));
            assert!(report.contains(if md { "## Per-class AP50" } else { "per_class_ap50," }));
        }
    });
}
