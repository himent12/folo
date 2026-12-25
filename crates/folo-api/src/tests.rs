//! Unit tests of the wire format: defaults, compatibility, SSE round trips, and exact EMA floats.

use serde_json::{Value, json};

use super::*;

const OLD_MODEL: &str = r#"{"id":"m_1","name":"a","arch":"folo-n","imgsz":640,"classes":["x"],"params":1,"flops_g":1.0,"bytes":1,"created":"2026-01-01T00:00:00Z","run_id":null,"metrics":null}"#;

#[test]
fn unknown_enums_additive_fields_and_events() {
    assert_eq!(serde_json::from_value::<Optimizer>(json!("lion")).unwrap(), Optimizer::Unknown);
    assert_eq!(
        serde_json::from_value::<ResolvedOptimizer>(json!("lion")).unwrap(),
        ResolvedOptimizer::Unknown
    );

    let h: Health =
        serde_json::from_str(r#"{"status":"ok","version":"0.1.0","api":"v1","mock":false}"#).unwrap();
    assert!(h.features.is_empty() && serde_json::to_value(&h).unwrap().get("features").is_none());

    let old_sys =
        r#"{"cpu":{"name":"c","threads":2,"util":0},"memory":{"used_bytes":1,"total_bytes":2},"gpus":[]}"#;
    let s: SystemResponse = serde_json::from_str(old_sys).unwrap();
    assert_eq!((s.capabilities, s.features.len(), s.data_dir), (None, 0, None));
    let cap_v = serde_json::to_value(Capabilities::default()).unwrap();
    assert!(
        cap_v["amp"]["reason"].is_null() && cap_v["tensor_cores"].as_object().unwrap().contains_key("reason")
    );

    let m: Model = serde_json::from_str(OLD_MODEL).unwrap();
    assert_eq!((m.head, m.trained_with, m.precision, m.fused, m.v2), (Head::O2m, None, None, None, None));
    let mv = serde_json::to_value(&m).unwrap();
    assert!(
        mv["head"] == "o2m"
            && mv["trained_with"].is_null()
            && mv.get("precision").is_none()
            && mv.get("fused").is_none()
            && mv.get("v2").is_none()
    );
    let compact_v2 = ModelV2Config::compact_default();
    let cv2 = serde_json::to_value(compact_v2).unwrap();
    assert_eq!(
        cv2,
        json!({ "spec": 3, "plus": false, "iou_head": false, "spd_stem": true, "fullpad": true })
    );
    let frontier_v2 = ModelV2Config {
        plus: true,
        fdr_loops: 1,
        mhc_neck: true,
        wide_p5: true,
        spatial_pe: true,
        area_attn: true,
        aifi_layers: 2,
        fdr_cls_ctx: true,
        ..compact_v2
    };
    let fv2 = serde_json::to_value(frontier_v2).unwrap();
    assert_eq!(serde_json::from_value::<ModelV2Config>(fv2.clone()).unwrap(), frontier_v2);
    assert_eq!(serde_json::from_value::<ModelV2Config>(json!({ "spec": 3 })).unwrap(), compact_v2);
    assert_eq!(
        (&fv2["fdr_loops"], &fv2["mhc_neck"], &fv2["aifi_layers"]),
        (&json!(1), &json!(true), &json!(2))
    );
    for p in [r#""bf16""#, r#""F16""#, "null", "16"] {
        let j = OLD_MODEL.replace(r#""metrics":null"#, &format!(r#""metrics":null,"precision":{p}"#));
        assert_eq!(serde_json::from_str::<Model>(&j).unwrap().precision, None, "{p}");
    }

    let c: TrainConfig = serde_json::from_str(r#"{"dataset_id":"ds_1"}"#).unwrap();
    assert_eq!((c.epochs, c.arch, c.device.as_str()), (100, Arch::N, "auto"));
    let cv = serde_json::to_value(&c).unwrap();
    for k in ["cos_lr", "patience", "lrf", "warmup_epochs"] {
        assert!(cv.get(k).is_none(), "optional `{k}` must be omitted");
    }

    let eb = ErrorBody { error: ApiError { code: "x".into(), message: "y".into(), hint: None } };
    assert_eq!(serde_json::to_string(&eb).unwrap(), r#"{"error":{"code":"x","message":"y","hint":null}}"#);

    let ev = RunEvent::Status(StatusEvent::new(RunStatus::Running, None).with_length(100, 50));
    assert_eq!(RunEvent::from_sse(ev.name(), &ev.data_json()).unwrap().unwrap(), ev);
    assert!(RunEvent::from_sse("future", "{}").is_none());
    assert_eq!(
        serde_json::from_str::<StatusEvent>(r#"{"status":"running","error":null}"#).unwrap(),
        StatusEvent::new(RunStatus::Running, None)
    );

    let fb = SplitFallback::empty_split(Split::Val, Split::Train, "shapes", 80);
    assert!(
        fb.reason == "empty_split" && fb.message.contains("'shapes'") && fb.message.contains("training-set")
    );

    // Additive wire compatibility: ModelEval explicit null provenance keys, LabelRun empty id omission, legacy Step.
    let ev_val = serde_json::to_value(ModelEval {
        pr: vec![],
        confusion: vec![],
        per_class: vec![],
        images: 0,
        best_f1_conf: None,
        dataset_id: None,
        dataset_name: None,
        split: None,
        split_fallback: None,
        confusion_conf: None,
        confusion_iou: None,
    })
    .unwrap();
    for k in ["dataset_id", "dataset_name", "split", "split_fallback", "confusion_conf", "confusion_iou"] {
        assert!(ev_val.as_object().unwrap().get(k).is_some_and(Value::is_null), "missing null `{k}`");
    }
    let lr: LabelRun = serde_json::from_str(
        r#"{"agent":"claude","model":null,"effort":"medium","started":"2026-01-01T00:00:00Z","finished":null,"total":0,"done":0,"failed":0,"outcome":null,"error":null,"usage":{"calls":0,"input_tokens":0,"cached_input_tokens":0,"output_tokens":0,"cost_usd":null}}"#,
    )
    .unwrap();
    assert!(lr.id.is_empty() && serde_json::to_value(&lr).unwrap().get("id").is_none());
    let step: Step = serde_json::from_str(
        r#"{"epoch":1,"step":2,"lr":0.01,"loss":{"box":0.5,"cls":0.3,"dfl":0.2,"total":1.0},"imgs_per_s":10.0,"eta_s":5.0}"#,
    )
    .unwrap();
    assert_eq!((step.steps_per_epoch, step.epochs), (0, 0));
}

#[test]
fn the_resolved_ema_pair_round_trips_to_the_bit() {
    let decay: f64 = 1.0 - 1.0 / 11.0;
    let mut v = json!({
        "optimizer": "musgd", "lr0": 0.01, "lrf": 0.01, "cos_lr": false, "momentum": 0.937,
        "weight_decay": 0.0005, "batch": 16, "accumulate": 4, "nbs": 64, "optimizer_steps_per_epoch": 1,
        "warmup_iters": 3, "warmup_epochs": 3.0, "warmup_momentum": 0.8, "warmup_bias_lr": 0.1,
    });
    assert_eq!(serde_json::from_value::<ResolvedTrain>(v.clone()).unwrap().ema_decay, None);
    v["ema_decay"] = Value::Null;
    assert_eq!(serde_json::from_value::<ResolvedTrain>(v.clone()).unwrap().ema_decay, None);
    v["ema_decay"] = decay.into();
    v["ema_tau"] = 2.2.into();
    let text = v.to_string();
    let a: ResolvedTrain = serde_json::from_str(&text).unwrap();
    assert_eq!((a.ema_decay.map(f64::to_bits), a.ema_tau), (Some(decay.to_bits()), Some(2.2)));
    assert!(serde_json::from_str::<ResolvedTrain>(&text.replace("0.9090909090909091", "1e400")).is_err());
}

#[test]
fn inference_preset_and_profile_wire_compatibility() {
    assert_eq!(InferencePreset::default(), InferencePreset::Balanced);
    assert_eq!(
        InferencePreset::ALL,
        [InferencePreset::Fast, InferencePreset::Balanced, InferencePreset::Accurate]
    );
    assert_eq!(serde_json::from_value::<InferencePreset>(json!("turbo")).unwrap(), InferencePreset::Unknown);
    assert_eq!(serde_json::from_value::<InferenceTask>(json!("stream")).unwrap(), InferenceTask::Unknown);
    assert_eq!("BALANCED".parse::<InferencePreset>().unwrap(), InferencePreset::Balanced);
    assert!("turbo".parse::<InferencePreset>().is_err());

    let eff: EffectiveInference = serde_json::from_value(json!({
        "imgsz": 640, "rect": true, "conf": 0.25, "iou": 0.78, "max_det": 300,
        "head": "o2m", "fusion": "sebf", "score": "dfl-rank"
    }))
    .unwrap();
    assert_eq!(
        (
            eff.preset,
            eff.task,
            eff.multi_label,
            eff.nms_kind.as_str(),
            eff.nms_sigma,
            eff.refine_edges,
            eff.fusion_iou,
            eff.iou_alpha
        ),
        (None, InferenceTask::Predict, false, "standard", None, false, 0.75, 0.5)
    );
    let eff_v = serde_json::to_value(&eff).unwrap();
    for k in ["preset", "nms_sigma", "overrides", "notes"] {
        assert!(eff_v.get(k).is_none(), "optional `{k}` should be omitted when empty");
    }

    let mut eff_gauss = eff.clone();
    eff_gauss.nms_kind = "soft_gaussian".into();
    eff_gauss.nms_sigma = Some(0.4);
    let eff_gauss_rt: EffectiveInference =
        serde_json::from_str(&serde_json::to_string(&eff_gauss).unwrap()).unwrap();
    assert_eq!(eff_gauss_rt.nms_sigma, Some(0.4));

    // Sub-0.05 ms profile latencies must preserve comparison precision so wire `median_ms` never contradicts `meets_budget`.
    let sub_ms_entry = PresetProfileEntry {
        preset: InferencePreset::Fast,
        effective: eff,
        median_ms: 0.010031,
        p90_ms: 0.010045,
        p95_ms: 0.010052,
        min_ms: 0.010012,
        max_ms: 0.010064,
        preprocess_ms: 0.001015,
        inference_ms: 0.008011,
        postprocess_ms: 0.001005,
        mean_detections: 0.0,
        meets_budget: Some(false),
    };
    let entry_v = serde_json::to_value(&sub_ms_entry).unwrap();
    assert!(
        entry_v["median_ms"].as_f64().unwrap() > 0.01002,
        "serialized median_ms must not round down below budget 0.01002: {entry_v}"
    );
    assert_eq!(entry_v["meets_budget"], json!(false));

    let req: InferenceProfileRequest = serde_json::from_str("{}").unwrap();
    assert_eq!(req, InferenceProfileRequest::default());
    assert_eq!(serde_json::to_string(&req).unwrap(), "{}");

    let rep: InferenceProfileReport = serde_json::from_value(json!({
        "arch": "folo-n", "device": "cpu", "precision": "f32",
        "probe_size": { "width": 640, "height": 480 }, "probe_source": "synthetic",
        "warmup": 3, "repeats": 10, "presets": [],
        "recommended": "balanced", "selected": "balanced", "reason": "ok"
    }))
    .unwrap();
    assert_eq!(
        (rep.model_id, rep.task, rep.overridden, rep.meets_budget),
        (None, InferenceTask::Predict, false, None)
    );

    // Legacy PredictResponse and ValReport without `effective` deserialize cleanly and omit `effective` when None.
    let old_pred: PredictResponse = serde_json::from_value(json!({
        "model_id": "m_1", "image": { "width": 640, "height": 480 }, "boxes": [],
        "timing": { "preprocess_ms": 0.5, "inference_ms": 2.0, "postprocess_ms": 0.2, "total_ms": 2.7 },
        "device": "cpu"
    }))
    .unwrap();
    assert!(old_pred.effective.is_none());
    assert!(serde_json::to_value(&old_pred).unwrap().get("effective").is_none());

    let old_val: ValReport = serde_json::from_value(json!({
        "model_id": "m_1", "dataset_id": "ds_1", "split": "val", "imgsz": 640, "images": 10,
        "val": { "map50": 0.5, "map50_95": 0.3, "precision": 0.6, "recall": 0.5, "per_class": [] },
        "timing": { "total_s": 1.0, "per_image_ms": 100.0 }
    }))
    .unwrap();
    assert!(old_val.effective.is_none());
    assert!(serde_json::to_value(&old_val).unwrap().get("effective").is_none());
}

#[cfg(feature = "schema")]
#[test]
fn schema_leaves_unknown_out() {
    for (s, expected) in [
        (schemars::schema_for!(Optimizer), "musgd"),
        (schemars::schema_for!(ResolvedOptimizer), "musgd"),
        (schemars::schema_for!(InferencePreset), "balanced"),
        (schemars::schema_for!(InferenceTask), "predict"),
    ] {
        let v = serde_json::to_value(&s).unwrap().to_string();
        assert!(v.contains(expected) && !v.contains("unknown"), "{v}");
    }
    let eff_s = serde_json::to_value(schemars::schema_for!(EffectiveInference)).unwrap().to_string();
    assert!(
        eff_s.contains("refine_edges") && eff_s.contains("checkpoint_profile") && eff_s.contains("nms_sigma"),
        "{eff_s}"
    );
    let prof_s = serde_json::to_value(schemars::schema_for!(InferenceProfileReport)).unwrap().to_string();
    assert!(prof_s.contains("recommended") && prof_s.contains("meets_budget"), "{prof_s}");
    let v2_s = serde_json::to_value(schemars::schema_for!(ModelV2Config)).unwrap().to_string();
    for k in ["fdr_loops", "mhc_neck", "wide_p5", "spatial_pe", "area_attn", "aifi_layers", "fdr_cls_ctx"] {
        assert!(v2_s.contains(k), "ModelV2Config schema missing `{k}`: {v2_s}");
    }
}
