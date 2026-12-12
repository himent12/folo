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
    let csv = build_model_compare_csv(
        &[&a, &b],
        &archs,
        &["shapes".into(), "shapes".into()],
        &[Some(&ea), Some(&eb)],
        true,
    );
    assert!(
        csv.contains("\r\n")
            && !csv.contains("Evaluation caveat")
            && csv.lines().next().unwrap().contains("'=CMD(")
    );
    for needle in [
        "per_class_ap50_95,'=circle,0.650,0.700,+0.050",
        "per_class_ap50_95,square,0.750,0.730,-0.020",
        "per_class_ap50_95,star,,0.600,",
        "summary,Architecture,folo-n,folo2-n,",
        "summary,mAP50-95,0.700,0.742,+0.042",
    ] {
        assert!(csv.contains(needle), "missing {needle:?}");
    }
    let mixed_csv = build_model_compare_csv(
        &[&a, &b],
        &archs,
        &["Validation split of shapes".into(), "Training split of shapes".into()],
        &[Some(&ea), Some(&eb)],
        false,
    );
    assert_eq!(
        mixed_csv
            .split("\r\n")
            .find(|l| l.starts_with("summary,Evaluation caveat,"))
            .unwrap()
            .matches(',')
            .count(),
        4
    );

    // Markdown escaping & tables.
    let mut ma = sample_model("m_a", "base | [v1](http://x)", Arch::S, 0.624, 0.874);
    let mut mb = sample_model("m_b", "cand\nv2_`test`", Arch::S, 0.660, 0.900);
    ma.classes = vec!["part [left](right) | *a*".into()];
    mb.classes = ma.classes.clone();
    let (ema, emb) = (sample_eval(&[(0, 0.624, 0.874)]), sample_eval(&[(0, 0.660, 0.900)]));
    let md = build_model_compare_markdown(
        &[&ma, &mb],
        &[ModelArch::v1(Arch::S), ModelArch::v2(Arch::S)],
        &["shapes-hard".into(), "shapes-hard".into()],
        &[Some(&ema), Some(&emb)],
        false,
    );
    for needle in [
        "base \\| \\[v1\\]\\(http://x\\)",
        "cand v2\\_\\`test\\`",
        "part \\[left\\]\\(right\\) \\| \\*a\\*",
        "different datasets",
        "| mAP50-95 | 0.624 | 0.660 | +0.036 |",
    ] {
        assert!(md.contains(needle), "missing {needle:?}");
    }

    // Eval provenance split labels and mixed-source caveat.
    use crate::screens::models::groups::eval_set_with_report;
    use crate::store::Store;
    let store = Store::new(std::sync::Arc::new(MockBackend::new(4200, true)));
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
        ..sample_model("m_pub", "folo-n-coco", Arch::N, 0.82, 0.96)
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
    h.drive(|this, _, cx| {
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
            md.contains("## Summary metrics")
                && md.contains("## Per-class AP50-95")
                && md.contains("folo2-n")
        );
        let cand = this.model_compare.ids[1].clone();
        this.model_compare_make_baseline(&cand, cx);
        assert_eq!(this.model_compare.ids[0], cand);
    });
}
