//! Unit and headless UI tests for the Model Detail Export & Inference CLI builder,
//! including selective-`f32` INT8 quantization presets (`docs/CLI.md`).

use super::command::{
    CliExportFormat, FEATURE_EXPORT_DYNAMIC_AXES, ModelCliMode, ModelCliState, PredictInt8Target,
    PredictPrecision, QuantF32MacBudget, QuantF32Policy, QuantMethod, ServerExportSupport, build_model_cli,
    check_server_export_support, derive_quant_output_path, is_int8_model_path,
};
use crate::api::{Backend, Head, Model, ModelExportOptions, ModelSource, Split, mock::MockBackend};
use crate::app::Route;
use crate::app::test_helpers::AppHarness;

fn sample_model() -> Model {
    let mut m = MockBackend::new(4200, true).models().unwrap().remove(0);
    (m.path, m.head, m.fused) =
        (Some("D:/folo/runs/shapes-n/weights/best.folo".into()), Head::O2m, Some(false));
    m
}
fn model_at(path: &str) -> Model {
    Model { path: Some(path.into()), ..sample_model() }
}
fn pub_model() -> Model {
    Model { path: None, source: Some(ModelSource::Published), id: "folo-n-coco-v5".into(), ..sample_model() }
}
fn onnx_opts(decode: bool, dynamic_batch: bool, dynamic_hw: bool, half: bool) -> ModelExportOptions {
    ModelExportOptions { format: "onnx", decode, dynamic_batch, dynamic_hw, half }
}
fn derive_def(path: &str, method: QuantMethod) -> String {
    derive_quant_output_path(path, method, QuantF32Policy::Auto, QuantF32MacBudget::Pct5)
}
fn cmd(m: &Model, data: Option<&str>, st: &ModelCliState) -> String {
    build_model_cli(m, data, st).command
}

#[test]
fn onnx_export_combines_dynamic_axes_decode_half_and_server_spec() {
    let m = sample_model();
    let mut st = ModelCliState::default();
    let b = build_model_cli(&m, None, &st);
    assert_eq!(b.command, "folo export --model D:/folo/runs/shapes-n/weights/best.folo --format onnx");
    assert_eq!(b.server_export, Some(ModelExportOptions::plain("onnx")));

    st.onnx_dynamic_batch = true;
    let b = build_model_cli(&m, None, &st);
    assert!(b.command.contains("--dynamic-batch") && !b.command.contains("--dynamic "));
    assert_eq!(b.server_export, Some(onnx_opts(false, true, false, false)));

    (st.onnx_dynamic_hw, st.onnx_decode, st.onnx_half) = (true, true, true);
    let b = build_model_cli(&m, None, &st);
    assert_eq!(
        b.command,
        "folo export --model D:/folo/runs/shapes-n/weights/best.folo --format onnx --dynamic --decode --half"
    );
    assert_eq!(b.server_export, Some(onnx_opts(true, true, true, true)));

    let o2o = Model { head: Head::O2o, ..m };
    st.onnx_head_o2m = true;
    let b = build_model_cli(&o2o, None, &st);
    assert!(b.command.ends_with("--head o2m") && b.server_export.is_none(), "{}", b.command);
}

#[test]
fn server_export_support_gates_older_servers_and_remote_split_axes() {
    let (plain, sw, split, full) = (
        ModelExportOptions::plain("onnx"),
        onnx_opts(true, false, false, false),
        onnx_opts(false, true, false, false),
        onnx_opts(true, true, true, true),
    );
    let (f_sw, f_ax, f_w) = (
        folo_api::FEATURE_EXPORT_ONNX_SWITCHES.to_string(),
        FEATURE_EXPORT_DYNAMIC_AXES.to_string(),
        folo_api::FEATURE_WEIGHTS_ONNX.to_string(),
    );
    let (no_f, sw_f, sw_ax, all_f) =
        (vec![], vec![f_sw.clone()], vec![f_sw.clone(), f_ax.clone()], vec![f_sw, f_ax, f_w]);
    for (opts, feats, remote, ok) in [
        (plain, &no_f, false, true),
        (sw, &no_f, false, false),
        (sw, &sw_f, false, true),
        (split, &sw_f, false, false),
        (split, &sw_ax, false, true),
        (sw, &sw_f, true, false),
        (split, &all_f, true, false),
        (full, &all_f, true, true),
    ] {
        let got =
            matches!(check_server_export_support(opts, feats, remote), ServerExportSupport::Supported(_));
        assert_eq!(got, ok);
    }
    assert_eq!(
        derive_def("D:/models/best.FOLO", QuantMethod::Percentile),
        "D:/models/best-int8-percentile.folo"
    );
    assert!(is_int8_model_path("D:/models/best-INT8.FOLO"));
}

#[test]
fn quantize_selective_f32_presets_and_shell_unsafe_paths_stay_in_lockstep() {
    let mut m = model_at("D:/my models/best.folo");
    let ds = Some("D:/my data/shapes");
    let pfx = "folo quantize --model \"D:/my models/best.folo\" --data \"D:/my data/shapes\"";
    let mut st = ModelCliState {
        mode: ModelCliMode::Export,
        export_format: CliExportFormat::Int8Quantize,
        quant_method: QuantMethod::Mse,
        ..Default::default()
    };
    let b = build_model_cli(&m, ds, &st);
    assert_eq!(b.command, format!("{pfx} --method mse --output \"D:/my models/best-int8-mse.folo\""));
    assert!(b.quote_note.is_none() && b.server_export.is_none());

    for (meth, pol, macs, tail) in [
        (
            QuantMethod::Mse,
            QuantF32Policy::Auto,
            QuantF32MacBudget::Pct10,
            "--method mse --f32-policy auto --max-f32-macs 0.10 --output \"D:/my models/best-int8-mse-f32-10.folo\"",
        ),
        (
            QuantMethod::Mse,
            QuantF32Policy::P5Tail,
            QuantF32MacBudget::Pct10,
            "--method mse --f32-policy p5-tail --output \"D:/my models/best-int8-mse-p5-tail.folo\"",
        ),
        (
            QuantMethod::MinMax,
            QuantF32Policy::None,
            QuantF32MacBudget::Pct10,
            "--method minmax --f32-policy none --output \"D:/my models/best-int8-minmax-full.folo\"",
        ),
    ] {
        (st.quant_method, st.quant_f32_policy, st.quant_f32_macs) = (meth, pol, macs);
        let c = cmd(&m, ds, &st);
        assert_eq!(c, format!("{pfx} {tail}"));
        if pol == QuantF32Policy::P5Tail {
            assert!(!c.contains("--max-f32-macs"));
        }
    }
    (st.mode, st.predict_precision) = (ModelCliMode::Predict, PredictPrecision::Int8);
    assert_eq!(
        cmd(&m, ds, &st),
        "folo predict --model \"D:/my models/best-int8-minmax-full.folo\" <images> --precision int8"
    );

    assert!(
        is_int8_model_path("D:/models/best-int8-mse-p5-tail.folo")
            && is_int8_model_path("D:/models/best-int8-percentile-f32-10.folo")
    );
    assert_eq!(
        derive_quant_output_path(
            "D:/models/best-int8-mse-p5-tail.folo",
            QuantMethod::Percentile,
            QuantF32Policy::None,
            QuantF32MacBudget::Pct5
        ),
        "D:/models/best-int8-percentile-full.folo"
    );

    m.path = Some("D:/bad$path/best.folo".into());
    (st.mode, st.quant_method, st.quant_f32_policy, st.quant_f32_macs) =
        (ModelCliMode::Export, QuantMethod::Percentile, QuantF32Policy::Auto, QuantF32MacBudget::Pct5);
    let b = build_model_cli(&m, Some("D:/ok/shapes"), &st);
    assert_eq!(b.command, "folo quantize --model <model> --data D:/ok/shapes --output <output-int8>");
    assert!(b.quote_note.as_deref().is_some_and(
        |n| n.contains("D:/bad$path/best.folo") && n.contains("D:/bad$path/best-int8-percentile.folo")
    ));

    let pub_m = pub_model();
    assert_eq!(
        cmd(&pub_m, None, &ModelCliState::default()),
        "folo export --model folo-n-coco-v5 --format onnx"
    );
    assert_eq!(
        cmd(&pub_m, Some("D:/ok/shapes"), &st),
        "folo quantize --model folo-n-coco-v5 --data D:/ok/shapes --output folo-n-coco-v5-int8-percentile.folo"
    );
}

#[test]
fn predict_flags_reflect_sahi_tta_track_int8_target_and_utf8_paths() {
    let m = sample_model();
    let mut st = ModelCliState {
        mode: ModelCliMode::Predict,
        predict_sahi: true,
        predict_track: true,
        predict_precision: PredictPrecision::F16,
        predict_conf: 0.40,
        predict_iou: 0.55,
        ..Default::default()
    };
    assert_eq!(
        cmd(&m, None, &st),
        "folo predict --model D:/folo/runs/shapes-n/weights/best.folo <images> --conf 0.40 --iou 0.55 --precision f16 --tile 640 --track"
    );

    let o2o = Model { head: Head::O2o, ..m.clone() };
    assert!(!cmd(&o2o, None, &st).contains("--iou"));

    (st.predict_sahi, st.predict_tta, st.predict_track) = (false, true, false);
    assert!(cmd(&o2o, None, &st).contains("--iou 0.55"));

    (st.predict_precision, st.quant_method, st.predict_conf, st.predict_iou) =
        (PredictPrecision::Int8, QuantMethod::Percentile, 0.25, 0.70);
    assert_eq!(
        cmd(&m, None, &st),
        "folo predict --model D:/folo/runs/shapes-n/weights/best-int8-percentile.folo <images> --precision int8 --tta"
    );

    assert!(
        is_int8_model_path("D:/models/best-int8-2.folo")
            && is_int8_model_path("D:/models/best-int8-percentile-recal.folo")
    );
    for (src, meth, want) in [
        ("D:/models/best-int8-2.folo", QuantMethod::MinMax, "D:/models/best-int8-minmax.folo"),
        (
            "D:/models/best-int8-percentile.folo",
            QuantMethod::Percentile,
            "D:/models/best-int8-percentile-recal.folo",
        ),
        ("cafébest.folo", QuantMethod::Percentile, "cafébest-int8-percentile.folo"),
        ("模型.folo", QuantMethod::MinMax, "模型-int8-minmax.folo"),
        ("日本語", QuantMethod::Mse, "日本語-int8-mse.folo"),
    ] {
        assert_eq!(derive_def(src, meth), want);
    }
}

#[test]
fn model_detail_renders_selective_f32_quantize_controls() {
    let mut h = AppHarness::open();
    h.drive_settle(|this, w, cx| {
        let mid = this.store.models.ready().unwrap()[0].id.clone();
        (this.model_cli.mode, this.model_cli.export_format, this.model_cli.quant_f32_policy) =
            (ModelCliMode::Export, CliExportFormat::Int8Quantize, QuantF32Policy::Auto);
        this.navigate(Route::Model(mid), w, cx);
    });
    h.assert_keys(&["model-cli-quant-method", "model-cli-quant-f32-policy", "model-cli-quant-f32-macs"]);

    let update = |h: &mut AppHarness, f: fn(&mut ModelCliState)| {
        h.notify_frame(|t, _| {
            f(&mut t.model_cli);
            t.focus.borrow_mut().clear();
        });
    };
    update(&mut h, |c| c.quant_f32_policy = QuantF32Policy::P5Tail);
    h.assert_keys(&["model-cli-quant-f32-policy"]);
    h.assert_no_keys(&["model-cli-quant-f32-macs"]);

    update(&mut h, |c| {
        (c.mode, c.predict_precision, c.quant_f32_policy, c.quant_f32_macs) =
            (ModelCliMode::Predict, PredictPrecision::Int8, QuantF32Policy::Auto, QuantF32MacBudget::Pct15);
    });
    h.assert_keys(&[
        "model-cli-predict-int8-target",
        "model-cli-predict-quant-method",
        "model-cli-predict-quant-f32-policy",
        "model-cli-predict-quant-f32-macs",
    ]);

    update(&mut h, |c| c.quant_f32_policy = QuantF32Policy::None);
    h.assert_keys(&["model-cli-predict-quant-f32-policy"]);
    h.assert_no_keys(&["model-cli-predict-quant-f32-macs"]);

    h.drive(|this, w, cx| {
        let models = this.store.models.ready().unwrap();
        let next_mid = models.get(1).unwrap_or(&models[0]).id.clone();
        this.model_cli.predict_int8_target = Some(PredictInt8Target::QuantizedOutput);
        this.navigate(Route::Model(next_mid), w, cx);
        assert_eq!(this.model_cli.predict_int8_target, None);
    });
}

#[test]
fn predict_int8_recalibration_targets_current_or_quantized_output_explicitly() {
    let m = model_at("D:/models/best-int8-mse-p5-tail.folo");
    let custom = model_at("D:/models/custom-calibrated.folo");
    let mut st = ModelCliState {
        mode: ModelCliMode::Export,
        export_format: CliExportFormat::Int8Quantize,
        quant_method: QuantMethod::Mse,
        quant_f32_policy: QuantF32Policy::None,
        quant_f32_macs: QuantF32MacBudget::Pct5,
        predict_precision: PredictPrecision::Int8,
        predict_int8_target: None,
        ..Default::default()
    };
    assert!(cmd(&m, Some("D:/data/shapes"), &st).ends_with("--output D:/models/best-int8-mse-full.folo"));

    st.mode = ModelCliMode::Predict;
    let p_cur = build_model_cli(&m, None, &st);
    assert_eq!(
        p_cur.command,
        "folo predict --model D:/models/best-int8-mse-p5-tail.folo <images> --precision int8"
    );
    assert!(p_cur.hint.as_deref().is_some_and(|h| h.contains("requires an int8-calibrated")));

    use PredictInt8Target::*;
    use QuantF32MacBudget::*;
    use QuantF32Policy::{Auto, None as PolNone};
    for (mdl, target, pol, macs, file) in [
        (&m, Some(QuantizedOutput), PolNone, Pct5, "best-int8-mse-full.folo"),
        (&m, Some(QuantizedOutput), Auto, Pct10, "best-int8-mse-f32-10.folo"),
        (&custom, None, Auto, Pct10, "custom-calibrated-int8-mse-f32-10.folo"),
        (&custom, Some(Current), Auto, Pct10, "custom-calibrated.folo"),
    ] {
        (st.predict_int8_target, st.quant_f32_policy, st.quant_f32_macs) = (target, pol, macs);
        assert_eq!(
            cmd(mdl, None, &st),
            format!("folo predict --model D:/models/{file} <images> --precision int8")
        );
    }
}

#[test]
fn validate_save_thresholds_and_predict_thresholds_share_path_and_exclude_conf() {
    let mut m = model_at("D:/my models/best.folo");
    let ds = Some("D:/my data/shapes");
    let vpfx = "folo val --model \"D:/my models/best.folo\" --data \"D:/my data/shapes\"";
    let ppfx = "folo predict --model \"D:/my models/best.folo\" <images>";
    let mut st = ModelCliState {
        mode: ModelCliMode::Validate,
        val_split: Split::Val,
        val_save_thresholds: true,
        ..Default::default()
    };
    let v = build_model_cli(&m, ds, &st);
    assert_eq!(v.command, format!("{vpfx} --save-thresholds \"D:/my models/best-thresholds.json\""));
    assert!(v.server_export.is_none() && v.quote_note.is_none());

    for (split, prec, save, tail) in [
        (Split::Test, PredictPrecision::F16, false, "--split test --precision f16"),
        (
            Split::Test,
            PredictPrecision::F32,
            true,
            "--split test --save-thresholds \"D:/my models/best-thresholds.test.json\"",
        ),
    ] {
        (st.val_split, st.predict_precision, st.val_save_thresholds) = (split, prec, save);
        assert_eq!(cmd(&m, ds, &st), format!("{vpfx} {tail}"));
    }

    (st.mode, st.predict_precision, st.predict_conf, st.predict_use_thresholds) =
        (ModelCliMode::Predict, PredictPrecision::F32, 0.55, true);
    let p = cmd(&m, None, &st);
    assert_eq!(p, format!("{ppfx} --thresholds \"D:/my models/best-thresholds.test.json\""));
    assert!(!p.contains("--conf"), "{p}");

    st.val_split = Split::Val;
    assert_eq!(cmd(&m, None, &st), format!("{ppfx} --thresholds \"D:/my models/best-thresholds.json\""));
    let mt = model_at("D:/my models/best-test.folo");
    assert_eq!(
        cmd(&mt, None, &st),
        "folo predict --model \"D:/my models/best-test.folo\" <images> --thresholds \"D:/my models/best-test-thresholds.json\""
    );

    m.path = Some("D:/bad$dir/best.folo".into());
    (st.mode, st.val_split, st.val_save_thresholds) = (ModelCliMode::Validate, Split::Val, true);
    let v_unsafe = build_model_cli(&m, Some("D:/ok/shapes"), &st);
    assert_eq!(
        v_unsafe.command,
        "folo val --model <model> --data D:/ok/shapes --save-thresholds <thresholds.json>"
    );
    assert!(v_unsafe.quote_note.as_deref().is_some_and(|n| n.contains("best-thresholds.json")));

    (st.mode, st.predict_use_thresholds) = (ModelCliMode::Predict, true);
    assert_eq!(
        cmd(&pub_model(), None, &st),
        "folo predict --model folo-n-coco-v5 <images> --thresholds folo-n-coco-v5-thresholds.json"
    );

    let (vm, qm) = (model_at("D:/models/best.folo"), model_at("D:/models/best-int8-mse.folo"));
    (st.quant_method, st.quant_f32_policy, st.val_save_thresholds) =
        (QuantMethod::Mse, QuantF32Policy::P5Tail, true);
    for (mdl, mode, prec, target, want) in [
        (
            &vm,
            ModelCliMode::Validate,
            PredictPrecision::F16,
            None,
            "folo val --model D:/models/best.folo --data D:/data/shapes --precision f16 --save-thresholds D:/models/best-f16-thresholds.json",
        ),
        (
            &vm,
            ModelCliMode::Predict,
            PredictPrecision::F16,
            None,
            "folo predict --model D:/models/best.folo <images> --thresholds D:/models/best-f16-thresholds.json --precision f16",
        ),
        (
            &vm,
            ModelCliMode::Validate,
            PredictPrecision::Int8,
            Some(PredictInt8Target::QuantizedOutput),
            "folo val --model D:/models/best-int8-mse-p5-tail.folo --data D:/data/shapes --precision int8 --save-thresholds D:/models/best-int8-mse-p5-tail-thresholds.json",
        ),
        (
            &vm,
            ModelCliMode::Predict,
            PredictPrecision::Int8,
            Some(PredictInt8Target::QuantizedOutput),
            "folo predict --model D:/models/best-int8-mse-p5-tail.folo <images> --thresholds D:/models/best-int8-mse-p5-tail-thresholds.json --precision int8",
        ),
        (
            &vm,
            ModelCliMode::Predict,
            PredictPrecision::Int8,
            Some(PredictInt8Target::Current),
            "folo predict --model D:/models/best.folo <images> --thresholds D:/models/best-int8-thresholds.json --precision int8",
        ),
        (
            &qm,
            ModelCliMode::Validate,
            PredictPrecision::Int8,
            Some(PredictInt8Target::Current),
            "folo val --model D:/models/best-int8-mse.folo --data D:/data/shapes --precision int8 --save-thresholds D:/models/best-int8-mse-thresholds.json",
        ),
        (
            &qm,
            ModelCliMode::Validate,
            PredictPrecision::F32,
            Some(PredictInt8Target::Current),
            "folo val --model D:/models/best-int8-mse.folo --data D:/data/shapes --save-thresholds D:/models/best-int8-mse-f32-thresholds.json",
        ),
    ] {
        (st.mode, st.predict_precision, st.predict_int8_target) = (mode, prec, target);
        assert_eq!(cmd(mdl, Some("D:/data/shapes"), &st), want);
    }
}
