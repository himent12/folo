//! Deterministic unit and headless UI tests for side-by-side Model Compare (`Route::ModelCompare`)
//! and CSV / Markdown comparison export.

use super::*;
use crate::api::mock::MockBackend;
use crate::api::{Arch, Backend, ClassMetrics, Head, Model, ModelEval, ModelMetrics, ModelSource, Split};
use crate::app::test_helpers::AppHarness;
use crate::arch::ModelArch;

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
fn summary_omits_a_tied_cutoff_with_no_correct_detections() {
    let mut model = sample_model("m_zero", "untrained", Arch::N, 0., 0.);
    let metrics = model.metrics.as_mut().unwrap();
    metrics.best_f1_conf = Some(1.);
    metrics.precision = 0.;
    metrics.recall = 0.;
    let (_, get_conf, ..) = data::SUMMARY_METRICS.iter().find(|row| row.0 == "Best F1 conf").unwrap();
    assert_eq!(get_conf(&model), None);
}

#[test]
fn csv_export_has_uniform_columns_signed_deltas_and_formula_injection_protection() {
    let mut a = sample_model("m_a", "=CMD(\"calc\")", Arch::N, 0.700, 0.900);
    a.classes = vec!["=circle".into(), "square".into()];
    let mut b = sample_model("m_b", "folo2-n-best", Arch::N, 0.742, 0.915);
    (b.head, b.classes) = (Head::O2o, vec!["=circle".into(), "square".into(), "star".into()]);
    let ea = sample_eval(&[(0, 0.650, 0.880), (1, 0.750, 0.920)]);
    let eb = sample_eval(&[(0, 0.700, 0.910), (1, 0.730, 0.900), (2, 0.600, 0.800)]);
    let archs = [ModelArch::v1(Arch::N), ModelArch::v2(Arch::N)];

    let csv = build_model_compare_csv(
        &[&a, &b],
        &archs,
        &["shapes".into(), "shapes".into()],
        &[Some(&ea), Some(&eb)],
        true,
    );
    assert!(csv.contains("\r\n"), "RFC 4180 CRLF");
    let lines: Vec<&str> = csv.split("\r\n").filter(|l| !l.is_empty()).collect();
    assert!(lines.len() >= 18, "summary + per-class rows: {lines:#?}");
    assert!(lines[0].contains("'=CMD("), "neutralizes formula header: {}", lines[0]);
    for needle in [
        "per_class_ap50_95,'=circle,0.650,0.700,+0.050",
        "per_class_ap50_95,square,0.750,0.730,-0.020",
        "per_class_ap50_95,star,,0.600,",
        "summary,Architecture,folo-n,folo2-n,",
        "summary,Family,FOLO v1,FOLO v2,",
        "summary,mAP50-95,0.700,0.742,+0.042",
    ] {
        assert!(csv.contains(needle), "missing {needle:?} in {csv}");
    }
    assert!(!csv.contains("Evaluation caveat"), "no caveat when same_set=true");

    let mixed_csv = build_model_compare_csv(
        &[&a, &b],
        &archs,
        &["Validation split of shapes".into(), "Training split of shapes".into()],
        &[Some(&ea), Some(&eb)],
        false,
    );
    let caveat_line = mixed_csv.split("\r\n").find(|l| l.starts_with("summary,Evaluation caveat,")).unwrap();
    assert_eq!(caveat_line.matches(',').count(), 4, "uniform 5-column CSV row: {caveat_line}");
}

#[test]
fn markdown_export_escapes_markup_and_renders_summary_and_per_class_tables() {
    let mut a = sample_model("m_a", "base | [v1](http://x)", Arch::S, 0.624, 0.874);
    let mut b = sample_model("m_b", "cand\nv2_`test`", Arch::S, 0.660, 0.900);
    a.classes = vec!["part [left](right) | *a*".into()];
    b.classes = a.classes.clone();
    let (ea, eb) = (sample_eval(&[(0, 0.624, 0.874)]), sample_eval(&[(0, 0.660, 0.900)]));

    let md = build_model_compare_markdown(
        &[&a, &b],
        &[ModelArch::v1(Arch::S), ModelArch::v2(Arch::S)],
        &["shapes-hard".into(), "shapes-hard".into()],
        &[Some(&ea), Some(&eb)],
        false,
    );
    for needle in [
        "# Model comparison",
        "base \\| \\[v1\\]\\(http://x\\)",
        "cand v2\\_\\`test\\`",
        "part \\[left\\]\\(right\\) \\| \\*a\\*",
        "different datasets",
        "## Summary metrics",
        "## Per-class AP50-95",
        "| mAP50-95 | 0.624 | 0.660 | +0.036 |",
        "| Architecture | folo-s | folo2-s | — |",
    ] {
        assert!(md.contains(needle), "missing {needle:?} in {md}");
    }
}

#[test]
fn compare_uses_loaded_eval_provenance_for_split_labels_and_mixed_caveat() {
    use crate::screens::models::groups::eval_set_with_report;
    use crate::store::Store;

    let store = Store::new(std::sync::Arc::new(crate::api::mock::MockBackend::new(4200, true)));
    let mut a = sample_model("m_run_a", "run-a", Arch::N, 0.70, 0.90);
    let mut b = sample_model("m_run_b", "run-b", Arch::N, 0.75, 0.92);
    (a.run_id, b.run_id) = (Some("run_a".into()), Some("run_b".into()));
    let with_ds = |mut e: ModelEval, split: Split| {
        (e.dataset_id, e.dataset_name, e.split) =
            (Some("ds_8f2c".into()), Some("shapes".into()), Some(split));
        e
    };
    let mut ea = with_ds(sample_eval(&[(0, 0.70, 0.90)]), Split::Train);
    let eb = with_ds(sample_eval(&[(0, 0.75, 0.92)]), Split::Val);

    assert_eq!(eval_set_with_report(&store, &a, Some(&ea)).label, "Training split of shapes");
    assert_eq!(eval_set_with_report(&store, &b, Some(&eb)).label, "Validation split of shapes");
    assert!(!same_eval_set_with_evals(&store, &[&a, &b], &[Some(&ea), Some(&eb)]));
    ea.split = Some(Split::Val);
    assert!(same_eval_set_with_evals(&store, &[&a, &b], &[Some(&ea), Some(&eb)]));

    let imp = sample_model("m_imp", "imported", Arch::N, 0.80, 0.95);
    let pub_m = Model {
        source: Some(ModelSource::Published),
        ..sample_model("m_pub", "folo-n-coco", Arch::N, 0.82, 0.96)
    };
    let imp_set = eval_set_with_report(&store, &imp, Some(&eb));
    assert_eq!(imp_set.label, "Imported · split unknown");
    assert!(!imp_set.ranked);
    assert_eq!(eval_set_with_report(&store, &pub_m, Some(&eb)).label, "Published weights · split unknown");
    assert!(!same_eval_set_with_evals(&store, &[&b, &imp], &[Some(&eb), Some(&eb)]));
}

#[test]
fn filename_slugs_cleanly() {
    let a = sample_model("m_1", "Shapes Hard (v2)", Arch::S, 0.7, 0.9);
    let b = sample_model("m_2", "Baseline/v1", Arch::S, 0.6, 0.8);
    assert_eq!(model_compare_filename(&[&a, &b], "csv"), "shapes-hard-v2-vs-baseline-v1-compare.csv");
    assert_eq!(model_compare_filename(&[&a, &b], "md"), "shapes-hard-v2-vs-baseline-v1-compare.md");
}

#[test]
fn model_compare_screen_opens_switches_baseline_and_copies_csv_and_markdown() {
    let mut h = AppHarness::open();
    h.drive_settle(|this, w, cx| this.open_model_compare(Some("m_7c12".into()), w, cx));
    h.assert_keys(&["model-cmp-copy-csv", "model-cmp-save-csv", "model-cmp-copy-md", "model-cmp-save-md"]);
    h.drive(|this, _, cx| {
        assert_eq!(this.route, Route::ModelCompare);
        assert_eq!(this.model_compare.ids.first().map(String::as_str), Some("m_7c12"));
        assert!(this.model_compare.ids.len() >= 2);
        this.export_model_compare(false, false, cx);
        let csv = cx.read_from_clipboard().and_then(|c| c.text()).unwrap_or_default();
        assert!(csv.contains("summary,Architecture,folo2-n,") && csv.contains("per_class_ap50_95,"), "{csv}");
        this.export_model_compare(true, false, cx);
        let md = cx.read_from_clipboard().and_then(|c| c.text()).unwrap_or_default();
        assert!(
            md.contains("## Summary metrics")
                && md.contains("## Per-class AP50-95")
                && md.contains("folo2-n"),
            "{md}"
        );
        let cand = this.model_compare.ids[1].clone();
        this.model_compare_make_baseline(&cand, cx);
        assert_eq!(this.model_compare.ids[0], cand);
    });
}
