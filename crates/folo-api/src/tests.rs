//! Unit tests of the wire format: defaults, round trips and compatibility (older servers' responses still parse,
//! unknown enum values from newer ones decode as `Unknown`, the schema leaves `Unknown` out).

use serde_json::{Value, json};

use super::*;

const OLD_MODEL: &str = r#"{"id":"m_1","name":"a","arch":"folo-n","imgsz":640,"classes":["x"],"params":1,"flops_g":1.0,"bytes":1,"created":"2026-01-01T00:00:00Z","run_id":null,"metrics":null}"#;

#[test]
fn unknown_optimizers_decode() {
    let opt = |s: &str| serde_json::from_value::<Optimizer>(json!(s)).unwrap();
    let res = |s: &str| serde_json::from_value::<ResolvedOptimizer>(json!(s)).unwrap();
    assert_eq!(
        [opt("auto"), opt("sgd"), opt("adamw"), opt("musgd"), opt("lion")],
        [Optimizer::Auto, Optimizer::Sgd, Optimizer::Adamw, Optimizer::Musgd, Optimizer::Unknown]
    );
    assert_eq!(
        [res("sgd"), res("adamw"), res("musgd"), res("lion")],
        [
            ResolvedOptimizer::Sgd,
            ResolvedOptimizer::Adamw,
            ResolvedOptimizer::Musgd,
            ResolvedOptimizer::Unknown
        ]
    );
    let c: TrainConfig = serde_json::from_value(json!({"dataset_id": "ds_1", "optimizer": "lion"})).unwrap();
    assert_eq!(c.optimizer, Optimizer::Unknown);
}

#[cfg(feature = "schema")]
#[test]
fn schema_leaves_unknown_out() {
    for s in [schemars::schema_for!(Optimizer), schemars::schema_for!(ResolvedOptimizer)] {
        let v = serde_json::to_value(&s).unwrap().to_string();
        assert!(v.contains("musgd") && !v.contains("unknown"), "{v}");
    }
}

#[test]
fn health_features_and_label_run_ids_are_additive() {
    let h: Health =
        serde_json::from_str(r#"{"status":"ok","version":"0.1.0","api":"v1","mock":false}"#).unwrap();
    assert!(h.features.is_empty() && serde_json::to_value(&h).unwrap().get("features").is_none());
    let run = r#"{"agent":"claude","model":null,"effort":"medium","started":"2026-11-18T10:00:00Z","finished":null,
        "total":2,"done":0,"failed":0,"outcome":null,"error":null,
        "usage":{"calls":0,"input_tokens":0,"cached_input_tokens":0,"output_tokens":0,"cost_usd":null}}"#;
    let r: LabelRun = serde_json::from_str(run).unwrap();
    assert!(r.id.is_empty() && serde_json::to_value(&r).unwrap().get("id").is_none());
}

#[test]
fn system_capabilities_are_additive() {
    let old =
        r#"{"cpu":{"name":"c","threads":2,"util":0},"memory":{"used_bytes":1,"total_bytes":2},"gpus":[]}"#;
    let s: SystemResponse = serde_json::from_str(old).unwrap();
    assert_eq!((s.capabilities, s.features.len(), s.data_dir), (None, 0, None));
    let v = json!({
        "cpu": {"name": "c", "threads": 2, "util": 0}, "memory": {"used_bytes": 1, "total_bytes": 2}, "gpus": [],
        "capabilities": {"device": "gpu:0", "tensor_cores": {"available": true}, "future": 1},
    });
    let c = serde_json::from_value::<SystemResponse>(v).unwrap().capabilities.unwrap();
    assert_eq!((c.device.as_str(), c.amp), ("gpu:0", AmpSupport::default()));
    assert!(c.tensor_cores.available && !c.tensor_cores.enabled && c.tensor_cores.reason.is_none());
    let v = serde_json::to_value(Capabilities::default()).unwrap();
    assert!(v["amp"]["reason"].is_null() && v["amp"].as_object().unwrap().contains_key("reason"), "{v}");
    assert!(v["tensor_cores"].as_object().unwrap().contains_key("reason"), "{v}");
    let new = SystemResponse {
        system: serde_json::from_str(old).unwrap(),
        data_dir: None,
        features: vec![],
        capabilities: Some(Capabilities::default()),
        gpu_pool: Some(GpuPool {
            device: "gpu:0".into(),
            live_bytes: 1,
            cached_bytes: 2,
            peak_live_bytes: 3,
        }),
    };
    let back: SystemInfo = serde_json::from_value(serde_json::to_value(&new).unwrap()).unwrap();
    assert_eq!(back, new.system);
}

#[test]
fn model_head_and_trained_with_are_additive() {
    let m: Model = serde_json::from_str(OLD_MODEL).unwrap();
    assert_eq!((m.head, m.trained_with), (Head::O2m, None));
    let v = serde_json::to_value(&m).unwrap();
    assert_eq!(v["head"], "o2m");
    assert!(v.as_object().unwrap().contains_key("trained_with") && v["trained_with"].is_null(), "{v}");
    let m =
        Model { head: Head::O2o, trained_with: Some(TrainedWith { amp: true, imgsz: 512, epochs: 80 }), ..m };
    let v = serde_json::to_value(&m).unwrap();
    assert_eq!(
        (&v["head"], &v["trained_with"]),
        (&json!("o2o"), &json!({ "amp": true, "imgsz": 512, "epochs": 80 }))
    );
    assert_eq!(serde_json::from_value::<Model>(v).unwrap(), m);
}

#[test]
fn model_precision_and_fused_are_additive() {
    let m: Model = serde_json::from_str(OLD_MODEL).unwrap();
    assert_eq!((m.precision, m.fused), (None, None));
    let v = serde_json::to_value(&m).unwrap();
    let o = v.as_object().unwrap();
    assert!(!o.contains_key("precision") && !o.contains_key("fused"), "{v}");
    for (p, s) in [(ModelPrecision::F32, "f32"), (ModelPrecision::F16, "f16")] {
        assert_eq!((p.as_str(), ModelPrecision::parse(s)), (s, Some(p)));
        let m = Model { precision: Some(p), fused: Some(p == ModelPrecision::F16), ..m.clone() };
        let v = serde_json::to_value(&m).unwrap();
        assert_eq!((&v["precision"], &v["fused"]), (&json!(s), &json!(p == ModelPrecision::F16)));
        assert_eq!(serde_json::from_value::<Model>(v).unwrap(), m);
    }
    for p in [r#""bf16""#, r#""F16""#, "null", "16"] {
        let json = OLD_MODEL.replace(r#""metrics":null"#, &format!(r#""metrics":null,"precision":{p}"#));
        assert_eq!(serde_json::from_str::<Model>(&json).unwrap().precision, None, "{p}");
    }
}

#[test]
fn train_config_defaults() {
    let c: TrainConfig = serde_json::from_str(r#"{"dataset_id":"ds_1"}"#).unwrap();
    assert_eq!(
        (c.epochs, c.arch, c.device.as_str(), &c.augment),
        (100, Arch::N, "auto", &Augment::default())
    );
    assert_eq!((c.cos_lr, c.patience, c.lrf, c.warmup_epochs), (None, None, None, None));
    let v = serde_json::to_value(&c).unwrap();
    assert_eq!(
        (&v["arch"], &v["optimizer"], &v["weights"]),
        (&json!("folo-n"), &json!("auto"), &Value::Null)
    );
    let obj = v.as_object().unwrap();
    for k in ["cos_lr", "patience", "lrf", "warmup_epochs"] {
        assert!(!obj.contains_key(k), "optional `{k}` must be omitted when None: {v}");
    }
    let with_ov: TrainConfig = serde_json::from_value(json!({
        "dataset_id": "ds_1",
        "cos_lr": true,
        "patience": 25,
        "lrf": 0.05,
        "warmup_epochs": 1.5,
    }))
    .unwrap();
    assert_eq!(
        (with_ov.cos_lr, with_ov.patience, with_ov.lrf, with_ov.warmup_epochs),
        (Some(true), Some(25), Some(0.05), Some(1.5))
    );
    let roundtrip: TrainConfig = serde_json::from_value(serde_json::to_value(&with_ov).unwrap()).unwrap();
    assert_eq!(roundtrip, with_ov);
}

#[test]
fn error_hint_is_always_present() {
    let e = ErrorBody { error: ApiError { code: "x".into(), message: "y".into(), hint: None } };
    assert_eq!(serde_json::to_string(&e).unwrap(), r#"{"error":{"code":"x","message":"y","hint":null}}"#);
}

#[test]
fn run_event_roundtrip() {
    let ev = RunEvent::Status(StatusEvent::new(RunStatus::Running, None).with_length(100, 50));
    assert_eq!(RunEvent::from_sse(ev.name(), &ev.data_json()).unwrap().unwrap(), ev);
    assert!(RunEvent::from_sse("future", "{}").is_none());
}

#[test]
fn run_length_fields_default_for_older_servers() {
    let s: StatusEvent = serde_json::from_str(r#"{"status":"running","error":null}"#).unwrap();
    assert_eq!(s, StatusEvent::new(RunStatus::Running, None));
    let step: Step = serde_json::from_str(
        r#"{"epoch":1,"step":1,"lr":0.01,"loss":{"box":1,"cls":1,"dfl":1,"total":3},"imgs_per_s":1,"eta_s":5}"#,
    )
    .unwrap();
    assert_eq!((step.steps_per_epoch, step.epochs), (0, 0));
    let v = serde_json::to_value(StatusEvent::new(RunStatus::Queued, None).with_length(3, 7)).unwrap();
    assert_eq!((v["epochs"].as_u64(), v["steps_per_epoch"].as_u64()), (Some(3), Some(7)));
}

#[test]
fn eval_provenance_is_additive() {
    let e: ModelEval =
        serde_json::from_str(r#"{"pr":[],"confusion":[[0]],"per_class":[],"images":3}"#).unwrap();
    assert_eq!((e.dataset_id.as_deref(), e.dataset_name.as_deref(), e.split), (None, None, None));
    assert_eq!((e.split_fallback.as_ref(), e.confusion_conf, e.confusion_iou), (None, None, None));
    let v = serde_json::to_value(&e).unwrap();
    for k in ["dataset_id", "dataset_name", "split", "split_fallback", "confusion_conf", "confusion_iou"] {
        assert!(v.as_object().unwrap().contains_key(k) && v[k].is_null(), "{k}: {v}");
    }
    let fb = SplitFallback::empty_split(Split::Val, Split::Train, "shapes", 80);
    assert_eq!(fb.reason, "empty_split");
    assert!(
        fb.message.contains("'shapes'")
            && fb.message.contains("no val images")
            && fb.message.contains("train split (80 images)")
            && fb.message.contains("training-set")
    );
    let e = ModelEval {
        dataset_id: Some("ds_1".into()),
        dataset_name: Some("shapes".into()),
        split: Some(Split::Train),
        split_fallback: Some(fb),
        confusion_conf: Some(0.25),
        confusion_iou: Some(0.45),
        ..e
    };
    let v: Value = serde_json::from_str(&serde_json::to_string(&e).unwrap()).unwrap();
    assert_eq!(
        (v["split"].as_str(), v["split_fallback"]["requested"].as_str()),
        (Some("train"), Some("val"))
    );
    assert_eq!((v["confusion_conf"].as_f64(), v["confusion_iou"].as_f64()), (Some(0.25), Some(0.45)));
    assert_eq!(serde_json::from_value::<ModelEval>(v).unwrap(), e);
    let old = r#"{"model_id":"m","dataset_id":"d","split":"test","imgsz":64,"images":1,
        "val":{"map50":0,"map50_95":0,"precision":0,"recall":0,"per_class":[]},"timing":{"total_s":0,"per_image_ms":0}}"#;
    assert_eq!(serde_json::from_str::<ValReport>(old).unwrap().dataset_name, None);
}

#[test]
fn the_resolved_ema_pair_round_trips_to_the_bit() {
    let decay: f64 = 1.0 - 1.0 / 11.0;
    let v = json!({
        "optimizer": "musgd", "lr0": 0.01, "lrf": 0.01, "cos_lr": false, "momentum": 0.937, "weight_decay": 0.0005,
        "batch": 16, "accumulate": 4, "nbs": 64, "optimizer_steps_per_epoch": 1, "warmup_iters": 3,
        "warmup_epochs": 3.0, "warmup_momentum": 0.8, "warmup_bias_lr": 0.1,
    });
    let mut with = v.clone();
    with["ema_decay"] = decay.into();
    with["ema_tau"] = 2.2.into();
    let text = with.to_string();
    assert!(text.contains("0.9090909090909091"), "{text}");
    let a: ResolvedTrain = serde_json::from_str(&text).unwrap();
    assert_eq!((a.ema_decay.map(f64::to_bits), a.ema_tau), (Some(decay.to_bits()), Some(2.2)));
    assert_eq!(serde_json::from_value::<ResolvedTrain>(v.clone()).unwrap().ema_decay, None);
    let mut null = v;
    null["ema_decay"] = Value::Null;
    assert_eq!(serde_json::from_value::<ResolvedTrain>(null).unwrap().ema_decay, None);
    assert!(serde_json::from_str::<ResolvedTrain>(&text.replace("0.9090909090909091", "1e400")).is_err());
}
