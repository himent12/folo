use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use folo_api::{ExportFormat, ExportSpec, ModelEval, ModelPrecision, TrainedWith};

use super::meta::{fused, precision, trained_with};
use super::weights::DerivedLocks;
use super::*;
use crate::util::{run_single_flight_pair, run_single_flight_parallel, with_captured_logs};

fn write_tiny_model(path: &Path, seed: u64) {
    let mut m = folo_vision::FoloModel::with_rng(
        folo_nn::io::ModelConfig::new("n", 1).unwrap(),
        &mut folo_core::rng::Rng::seed(seed),
    )
    .unwrap();
    m.set_classes(vec!["cat".into()]).unwrap();
    m.set_imgsz(64);
    m.save(path).unwrap();
}

/// Writes a checkpoint without averaged weights, with its checksum.
fn write_checkpoint(path: &Path) {
    use folo_nn::io::{BestState, CheckpointParts, FileKind, ModelConfig, RngState, save_checkpoint};
    use folo_nn::optim::{Sgd, StandardGroups};
    use folo_nn::{DecayKind, LrSchedule};
    let mut model = folo_vision::FoloModel::with_rng(
        ModelConfig::new("n", 1).unwrap(),
        &mut folo_core::rng::Rng::seed(1),
    )
    .unwrap();
    model.set_classes(vec!["cat".into()]).unwrap();
    model.set_imgsz(64);
    let mut meta = model.metadata().unwrap();
    meta.kind = FileKind::Checkpoint;
    let parts = CheckpointParts {
        model: &model,
        ema: None,
        optimizer: &Sgd::new(StandardGroups::from_module(&model).into_groups(0.01, 0.9, 0.0)).unwrap(),
        schedule: &LrSchedule::new(DecayKind::Linear, 2, 10, 0.01, 0.0, 0.0, 0.8).unwrap(),
        rng: &RngState::default(),
        epoch: 1,
        best: BestState::default(),
        train_config: &serde_json::json!({}),
    };
    save_checkpoint(path, &meta, &parts).unwrap();
}

/// Flips a bit in the middle of the file.
fn damage(path: &Path) {
    let mut bytes = std::fs::read(path).unwrap();
    let middle = bytes.len() / 2;
    bytes[middle] ^= 1;
    std::fs::write(path, bytes).unwrap();
}

fn sample_eval(images: u32) -> ModelEval {
    ModelEval {
        pr: Vec::new(),
        confusion: Vec::new(),
        per_class: Vec::new(),
        images,
        best_f1_conf: None,
        dataset_id: None,
        dataset_name: None,
        split: None,
        split_fallback: None,
        confusion_conf: None,
        confusion_iou: None,
    }
}

fn is_waiter_parked(models: &Models, id: &str, key: &str) -> bool {
    models.evals.lock().unwrap().in_flight[&(id.to_string(), key.to_string())].waiters() >= 1
}

#[test]
fn header_meta_parsers_and_bounded_cache() {
    let t = |s: &str| trained_with(Some(&s.to_string()));
    assert_eq!(
        t(r#"{"name":"a","epochs":80,"imgsz":512,"amp":true,"head":"o2o","augment":{"mosaic":1.0}}"#),
        Some(TrainedWith { amp: true, imgsz: 512, epochs: 80 })
    );
    assert_eq!(t(r#"{"epochs":3,"imgsz":64}"#), Some(TrainedWith { amp: false, imgsz: 64, epochs: 3 }));
    assert_eq!(trained_with(None), None);
    for bad in [
        "",
        "not json",
        "[]",
        r#"{"epochs":3}"#,
        r#"{"epochs":-1,"imgsz":64}"#,
        r#"{"amp":"yes","epochs":3,"imgsz":64}"#,
    ] {
        assert_eq!(t(bad), None, "{bad}");
    }
    assert_eq!(
        (precision(Some("F32")), precision(Some("F16"))),
        (Some(ModelPrecision::F32), Some(ModelPrecision::F16))
    );
    for unknown in [None, Some("BF16"), Some("f16"), Some("")] {
        assert_eq!(precision(unknown), None, "{unknown:?}");
    }
    assert_eq!(
        (fused(None), fused(Some("false")), fused(Some("true"))),
        (Some(false), Some(false), Some(true))
    );
    assert_eq!((fused(Some("yes")), fused(Some("TRUE"))), (None, None));

    let mut cache = BoundedCache::new(2);
    cache.insert("a", 1);
    cache.insert("b", 2);
    assert_eq!(cache.get("a"), Some(&1));
    cache.insert("c", 3);
    assert!(
        cache.len() == 2 && cache.contains_key("a") && cache.contains_key("c") && !cache.contains_key("b")
    );
    assert_eq!(cache.insert("a", 10), Some(1));
    cache.insert("d", 4);
    assert!(cache.contains_key("a") && cache.contains_key("d") && !cache.contains_key("c"));
}

#[test]
fn compact_head_flops_follow_the_saved_architecture_and_resolution() {
    let dir = folo_test_support::TestDir::new("compact-model-meta");
    let path = dir.join("compact.folo");
    let mut cfg = folo_nn::io::ModelConfig::new("n", 80).unwrap();
    cfg.compact_box = true;
    let mut model = folo_vision::FoloModel::with_rng(cfg, &mut folo_core::rng::Rng::seed(7)).unwrap();
    model.set_imgsz(640);
    model.save(&path).unwrap();
    let mut meta = read_meta(&path).unwrap();
    assert!(meta.detector.as_ref().unwrap().compact_box);
    let cost = |m: &FileMeta| model_of("m_1".into(), "compact".into(), m, None, None).flops_g;
    assert_eq!(cost(&meta), 5.49);
    meta.imgsz = 320;
    assert_eq!(cost(&meta), 1.36);
}

#[test]
fn small_plus_catalog_uses_the_deeper_network_cost() {
    use folo_nn::io::{FileKind, Metadata, ModelConfig, safetensors};
    let dir = folo_test_support::TestDir::new("plus-model-meta");
    let file = dir.join("folo-s.folo");
    let mut cfg = ModelConfig::new_v2("s", 1).unwrap();
    cfg.plus = Some(true);
    let header = Metadata::new(FileKind::Weights, cfg, vec!["ball".into()], 640).unwrap();
    let weight = ("layer.weight".into(), folo_core::Tensor::zeros([1]));
    safetensors::write_file(&file, Some(&header.to_map()), &[weight]).unwrap();
    let mut meta = read_meta(&file).unwrap();
    let cost = |m: &FileMeta| model_of("folo-s".into(), "Small".into(), m, None, None).flops_g;
    assert_eq!(cost(&meta), 20.37);
    meta.imgsz = 320;
    assert_eq!(cost(&meta), 5.1);
    meta.detector.as_mut().unwrap().plus = Some(false);
    assert_eq!(cost(&meta), 4.53);
    // A config that cannot be counted does not take the model out of the list.
    meta.detector.as_mut().unwrap().scale = "q".into();
    assert_eq!(cost(&meta), 0.0);

    // Frontier v2 structural config round-trips through FileMeta -> Model.v2 and profile_for_model.
    let frontier_file = dir.join("frontier-v2.folo");
    let mut fcfg = ModelConfig::new_v2("s", 2).unwrap();
    (fcfg.plus, fcfg.iou_head, fcfg.spd_stem, fcfg.fullpad, fcfg.mal_bias_prior) =
        (Some(true), Some(false), Some(true), Some(true), Some(true));
    (
        fcfg.fdr_loops,
        fcfg.mhc_neck,
        fcfg.wide_p5,
        fcfg.spatial_pe,
        fcfg.area_attn,
        fcfg.aifi_layers,
        fcfg.fdr_cls_ctx,
        fcfg.fdr_edge_sample,
    ) = (Some(1), Some(true), Some(true), Some(true), Some(true), Some(2), Some(true), Some(true));
    fcfg.max_channels = folo_nn::io::scale_row_v2_spec_wide("s", fcfg.spec, true).unwrap().2;
    let fheader = Metadata::new(FileKind::Weights, fcfg, vec!["a".into(), "b".into()], 640).unwrap();
    safetensors::write_file(
        &frontier_file,
        Some(&fheader.to_map()),
        &[("layer.weight".into(), folo_core::Tensor::zeros([1]))],
    )
    .unwrap();
    let fmeta = read_meta(&frontier_file).unwrap();
    let fmodel = model_of("m_front".into(), "frontier".into(), &fmeta, None, None);
    let v2 = fmodel.v2.clone().expect("folo2 model carries v2 structural metadata");
    assert_eq!(
        v2,
        folo_api::ModelV2Config {
            spec: folo_nn::io::FOLO2_SPEC,
            plus: true,
            iou_head: false,
            spd_stem: true,
            fullpad: true,
            mal_bias_prior: true,
            fdr_loops: 1,
            mhc_neck: true,
            wide_p5: true,
            spatial_pe: true,
            area_attn: true,
            aifi_layers: 2,
            fdr_cls_ctx: true,
            fdr_edge_sample: true,
            vit_backbone: None,
            convnext_backbone: None,
            sta_rich: false,
            sparse_refine_k: 0,
            sparse_refine_layers: 0,
            sparse_refine_iter: false,
        }
    );
    assert!(!checkpoint_profile_for_model(&fmodel, &fmeta.arch_name).has_iou_head);
    let mut no_v2 = fmodel.clone();
    no_v2.v2 = None;
    assert!(!checkpoint_profile_for_model(&no_v2, &fmeta.arch_name).has_iou_head);
    let mut with_iou = fmodel;
    with_iou.v2.as_mut().unwrap().iou_head = true;
    assert!(checkpoint_profile_for_model(&with_iou, &fmeta.arch_name).has_iou_head);
    assert!(!checkpoint_profile_for_model(&with_iou, "folo-s").has_iou_head);
}

/// Two models that differ only in the backbone must look different in `GET /api/models` and in MCP's `list_models`.
#[test]
fn another_backbone_is_part_of_the_model_description() {
    use folo_nn::io::{FileKind, Metadata, ModelConfig, safetensors};
    let dir = folo_test_support::TestDir::new("backbone-model-meta");
    let describe = |name: &str, cfg: ModelConfig| {
        let file = dir.join(format!("{name}.folo"));
        let header = Metadata::new(FileKind::Weights, cfg, vec!["ball".into()], 640).unwrap();
        let weight = ("layer.weight".into(), folo_core::Tensor::zeros([1]));
        safetensors::write_file(&file, Some(&header.to_map()), &[weight]).unwrap();
        let model = model_of("m_1".into(), name.into(), &read_meta(&file).unwrap(), None, None);
        serde_json::to_value(model).unwrap()["v2"].take()
    };
    let v2 = |change: fn(&mut ModelConfig)| {
        let mut cfg = ModelConfig::new_v2("n", 1).unwrap();
        change(&mut cfg);
        cfg
    };
    let plain = serde_json::json!({
        "spec": 3, "plus": false, "iou_head": false, "spd_stem": true, "fullpad": true
    });
    let with = |extra: &[(&str, serde_json::Value)]| {
        let mut v = plain.clone();
        extra.iter().for_each(|(k, x)| v[*k] = x.clone());
        v
    };
    assert_eq!(describe("v1", ModelConfig::new("n", 1).unwrap()), serde_json::Value::Null);
    assert_eq!(describe("plain", v2(|_| ())), plain);
    assert_eq!(
        describe("convnext", v2(|c| c.convnext_backbone = Some("convnext_t".into()))),
        with(&[("convnext_backbone", "convnext_t".into())])
    );
    assert_eq!(
        describe("dinov2", v2(|c| c.vit_backbone = Some("dinov2_s_reg4".into()))),
        with(&[("vit_backbone", "dinov2_s_reg4".into())])
    );
    assert_eq!(
        describe("rich", v2(|c| (c.vit_backbone, c.sta_rich) = (Some("dinov2_s_reg4".into()), Some(true)))),
        with(&[("vit_backbone", "dinov2_s_reg4".into()), ("sta_rich", true.into())])
    );
}

#[test]
fn models_with_any_name_export() {
    let dir = folo_test_support::TestDir::new("models-export-names");
    let path = dir.join("w.folo");
    write_tiny_model(&path, 1);
    let models = Models::new(dir.join("home"));
    let meta = read_meta(&path).unwrap();
    let spec = ExportSpec { format: ExportFormat::FoloF16, onnx: Default::default() };
    for name in ["cats <v2>? \"best\" | *-best", "tab\there-best", &"long".repeat(80)] {
        let m = ModelRef::new(model_of("m_1".into(), name.into(), &meta, None, None), path.clone(), None);
        let out = models.export(&m, spec).unwrap_or_else(|e| panic!("{name:?}: {e}"));
        let file = Path::new(&out.path).file_name().unwrap().to_string_lossy().into_owned();
        assert!(
            file.ends_with("-f16.folo")
                && file.len() <= 255
                && !file.contains(['<', '>', '?', '"', '|', '*', '\t'])
        );
    }
}

#[test]
fn a_damaged_checkpoint_is_not_exported() {
    use crate::store::WeightsFormat::{F16, Onnx};
    let dir = folo_test_support::TestDir::new("models-export-damaged");
    let path = dir.join("last.folo");
    write_checkpoint(&path);
    let models = Models::new(dir.join("home"));
    let meta = read_meta(&path).unwrap();
    let m = ModelRef::new(model_of("m_1".into(), "last".into(), &meta, None, None), path.clone(), None);
    let specs = [ExportFormat::FoloF16, ExportFormat::Onnx]
        .map(|format| ExportSpec { format, onnx: Default::default() });
    let files = |dir: &Path| std::fs::read_dir(dir).map_or(0, |files| files.count());

    damage(&path);
    let refused = |error: Option<crate::error::Error>| {
        let error = error.expect("refused");
        let message = &error.body.message;
        assert_eq!((error.status.as_u16(), &*error.body.code), (422, "invalid_weights"), "{message}");
        assert!(message.contains("/last.folo does not match its checksum"), "{message}");
    };
    let derived = || [F16, Onnx(Default::default())].map(|format| models.derived_weights(&m, format).err());
    specs.map(|spec| models.export(&m, spec).err()).into_iter().chain(derived()).for_each(refused);
    assert!(files(&models.data_dir.join("exports")) == 0 && !models.weights_cache().exists());

    // What an older server made of the damaged file is not served either.
    let fk = FileKey::of(&path).unwrap();
    let key = format!("v2|{}|{}|{}", fk.path.display(), fk.len, file_mtime_nanos(&fk));
    let key = crate::util::fnv1a(key.as_bytes());
    std::fs::create_dir_all(models.weights_cache()).unwrap();
    for variant in ["f16.folo", "onnx"] {
        std::fs::write(models.weights_cache().join(format!("m_1.{key:016x}.{variant}")), "old").unwrap();
    }
    derived().into_iter().for_each(refused);

    // The same bit again, so the file is whole.
    damage(&path);
    for spec in specs {
        models.export(&m, spec).unwrap();
    }
    models.derived_weights(&m, F16).unwrap();
}

#[test]
fn a_damaged_weights_file_is_warned_about_once() {
    let dir = folo_test_support::TestDir::new("models-skipped");
    let models = Models::new(dir.join("home"));
    std::fs::create_dir_all(models.models_dir()).unwrap();
    let path = models.models_dir().join("broken.folo");
    std::fs::write(&path, b"not weights").unwrap();
    with_captured_logs(|logs| {
        let warnings = || logs().matches("skipping").count();
        for _ in 0..3 {
            assert!(models.scan().is_empty());
        }
        assert_eq!(warnings(), 1);
        std::fs::write(&path, b"still not weights").unwrap();
        assert!(models.scan().is_empty() && models.scan().is_empty());
        assert_eq!(warnings(), 2);
    });
    let err = models.meta(&path).unwrap_err();
    assert!(!models.warn_skipped(dir.join("gone.folo").as_path(), &err));
}

#[test]
fn eval_cached_singleflight_deduplicates_and_runs_distinct_models_in_parallel() {
    let dir = folo_test_support::TestDir::new("models-eval-sf");
    let models = Models::new(dir.join("home"));
    let calls = AtomicUsize::new(0);

    let (e1, e2) = run_single_flight_pair(
        |entered, release| {
            models
                .eval_cached_with("m_1", "k1", || {
                    calls.fetch_add(1, Ordering::SeqCst);
                    entered.wait();
                    release.wait();
                    Ok(sample_eval(42))
                })
                .unwrap()
        },
        || {
            models
                .eval_cached_with("m_1", "k1", || {
                    calls.fetch_add(1, Ordering::SeqCst);
                    Ok(sample_eval(99))
                })
                .unwrap()
        },
        || is_waiter_parked(&models, "m_1", "k1"),
        false,
    );
    assert_eq!((calls.load(Ordering::SeqCst), e1.unwrap().images, e2.images), (1, 42, 42));

    run_single_flight_parallel([("m_a", 10u32), ("m_b", 20u32)], |&(id, n), both| {
        let mut met = false;
        let got = models
            .eval_cached_with(id, "k", || {
                met = both.arrive(Duration::from_secs(5));
                Ok(sample_eval(n))
            })
            .unwrap();
        assert!(met && got.images == n);
    });

    let fail = AtomicBool::new(true);
    let (_, got) = run_single_flight_pair(
        |entered, release| {
            models
                .eval_cached_with("m_p", "kp", || {
                    entered.wait();
                    release.wait();
                    if fail.swap(false, Ordering::SeqCst) {
                        panic!("eval panic");
                    }
                    Ok(sample_eval(1))
                })
                .unwrap()
        },
        || models.eval_cached_with("m_p", "kp", || Ok(sample_eval(7))).unwrap(),
        || is_waiter_parked(&models, "m_p", "kp"),
        true,
    );
    assert_eq!(got.images, 7);
}

#[test]
fn derived_locks_allow_parallel_models_and_variants_while_serializing_same_pair() {
    let locks = Mutex::new(DerivedLocks::default());
    let rendezvous = crate::util::Rendezvous::new();
    std::thread::scope(|s| {
        let hs: Vec<_> = ["f16.folo", "onnx"]
            .map(|var| {
                let (locks, rendezvous) = (&locks, &rendezvous);
                s.spawn(move || {
                    let (m, v) = locks.lock().unwrap().pair("m_1", var);
                    let (_mg, _vg) = (m.read().unwrap(), v.lock().unwrap());
                    assert!(rendezvous.arrive(Duration::from_secs(5)));
                })
            })
            .into();
        hs.into_iter().for_each(|h| h.join().unwrap());
    });

    {
        let (m1a, v1a) = locks.lock().unwrap().pair("m_1", "f16.folo");
        let (m1b, v1b) = locks.lock().unwrap().pair("m_1", "f16.folo");
        assert!(Arc::ptr_eq(&m1a, &m1b) && Arc::ptr_eq(&v1a, &v1b));
        let _write_m1 = m1a.write().unwrap();
        assert!(m1b.try_read().is_err());
        let (m2, v2) = locks.lock().unwrap().pair("m_2", "f16.folo");
        let (_read_m2, _guard_v2) = (m2.read().unwrap(), v2.lock().unwrap());
    }

    let _held = locks.lock().unwrap().pair("m_3", "onnx");
    let guard = locks.lock().unwrap();
    assert_eq!((guard.models.len(), guard.variants.len()), (1, 1));
}

#[test]
fn stale_weight_detection_and_pruning_scope_to_model_and_version() {
    let dir = folo_test_support::TestDir::new("models-prune-stale");
    let models = Models::new(dir.join("home"));
    let cache = models.weights_cache();
    std::fs::create_dir_all(&cache).unwrap();

    let (cur_f16, cur_onnx, other) = (
        cache.join("m_1.0000000000000002.f16.folo"),
        cache.join("m_1.0000000000000002.onnx"),
        cache.join("m_2.0000000000000001.f16.folo"),
    );
    for p in [&cur_f16, &cur_onnx, &other] {
        std::fs::write(p, b"x").unwrap();
    }
    assert!(!models.has_stale_weights("m_1", "m_1.0000000000000002."));

    let old_onnx = cache.join("m_1.0000000000000001.onnx");
    std::fs::write(&old_onnx, b"x").unwrap();
    assert!(models.has_stale_weights("m_1", "m_1.0000000000000002."));

    models.remove_weights("m_1", Some("m_1.0000000000000002."));
    assert!(!old_onnx.exists() && cur_f16.exists() && cur_onnx.exists() && other.exists());

    models.forget_weights("m_1");
    assert!(!cur_f16.exists() && !cur_onnx.exists() && other.exists());
}

#[test]
fn models_caches_stay_bounded_and_file_model_tracks_disk_changes() {
    let dir = folo_test_support::TestDir::new("models-bounded-cache");
    let models = Models::with_caps(dir.join("home"), 2, 2, 2, 2);
    std::fs::create_dir_all(models.models_dir()).unwrap();

    let paths: Vec<_> = (0..3)
        .map(|i| {
            let p = models.models_dir().join(format!("m{i}.folo"));
            write_tiny_model(&p, i + 1);
            p
        })
        .collect();
    let (id0, id1, id2) = (file_model_id(&paths[0]), file_model_id(&paths[1]), file_model_id(&paths[2]));

    assert_eq!(models.scan().len(), 3);
    assert!(models.meta.lock().unwrap().len() <= 2);
    assert!(models.by_id.lock().unwrap().len() <= 2);
    {
        let meta = models.meta.lock().unwrap();
        assert!(meta.contains_key(&paths[0]) && meta.contains_key(&paths[1]));
    }
    {
        let by_id = models.by_id.lock().unwrap();
        assert!(by_id.contains_key(&id0) && by_id.contains_key(&id1));
    }
    assert_eq!(models.scan().len(), 3);
    {
        let meta = models.meta.lock().unwrap();
        assert!(meta.contains_key(&paths[0]) && meta.contains_key(&paths[1]));
    }

    let broken = models.models_dir().join("z_broken.folo");
    std::fs::write(&broken, b"not weights").unwrap();
    assert_eq!(models.file_model(&id2).unwrap().path, paths[2]);
    assert!(models.by_id.lock().unwrap().contains_key(&id2));
    assert!(models.meta.lock().unwrap().contains_key(&paths[2]));
    assert_eq!(models.skipped.lock().unwrap().len(), 0);
    std::fs::remove_file(&broken).unwrap();

    assert_eq!(models.file_model(&id2).unwrap().path, paths[2]);
    std::fs::remove_file(&paths[2]).unwrap();
    assert!(models.file_model(&id2).is_none() && !models.by_id.lock().unwrap().contains_key(&id2));

    let outside = dir.join("outside.folo");
    write_tiny_model(&outside, 99);
    assert!(!is_regular_model_file(&models.models_dir(), &outside));
    assert!(!is_regular_model_file(&models.models_dir(), &models.models_dir().join("not_a_model.txt")));
    let link_path = models.models_dir().join("link.folo");
    #[cfg(unix)]
    let linked = std::os::unix::fs::symlink(&outside, &link_path).is_ok();
    #[cfg(windows)]
    let linked = std::os::windows::fs::symlink_file(&outside, &link_path).is_ok();
    if linked {
        let link_id = file_model_id(&link_path);
        models.by_id.lock().unwrap().insert(link_id.clone(), link_path.clone());
        assert!(
            models.file_model(&link_id).is_none() && !models.by_id.lock().unwrap().contains_key(&link_id)
        );
        let _ = std::fs::remove_file(&link_path);
    }

    let err = Error::internal("corrupt");
    for i in 0..3 {
        let bad = models.models_dir().join(format!("bad{i}.folo"));
        std::fs::write(&bad, b"junk").unwrap();
        models.warn_skipped(&bad, &err);
    }
    assert!(models.skipped.lock().unwrap().len() <= 2);

    for i in 0..3 {
        models.eval_cached_with(&format!("m_{i}"), "k", || Ok(sample_eval(i))).unwrap();
    }
    assert!(models.evals.lock().unwrap().done.len() <= 2);
}

#[test]
fn published_model_reads_only_requested_asset() {
    let dir = folo_test_support::TestDir::new("models-published-single");
    let pub_dir = dir.join("published");
    std::fs::create_dir_all(&pub_dir).unwrap();
    let (p0, p1) = (&folo_api::weights::PUBLISHED[0], &folo_api::weights::PUBLISHED[1]);
    write_tiny_model(&pub_dir.join(p0.asset), 10);
    std::fs::write(pub_dir.join(p1.asset), b"corrupt").unwrap();

    let mut models = Models::new(dir.join("home"));
    models.set_published(Some(pub_dir));
    assert_eq!(models.published_model(p0.name).unwrap().model.id, p0.name);
    assert_eq!(models.skipped.lock().unwrap().len(), 0);
    assert!(models.published_model("does-not-exist").is_none());
}

#[test]
fn derived_weights_v2_cache_key_regenerates_and_prunes_stale_v1_f16_entries() {
    let dir = folo_test_support::TestDir::new("models-derived-v2-key");
    let home = dir.join("home");
    let models = Models::new(home.clone());
    let src = dir.join("coco_fit.folo");
    let classes: Vec<String> = folo_vision::preset::COCO_CLASSES.iter().map(|s| (*s).to_string()).collect();
    let mut m = folo_vision::FoloModel::with_rng(
        folo_nn::io::ModelConfig::new("n", 80).unwrap(),
        &mut folo_core::rng::Rng::seed(19),
    )
    .unwrap();
    m.set_classes(classes).unwrap();
    m.set_imgsz(64);
    m.set_coco_fit(true);
    m.save(&src).unwrap();

    let fk = FileKey::of(&src).unwrap();
    let old_v1_key =
        crate::util::fnv1a(format!("{}|{}|{}", fk.path.display(), fk.len, file_mtime_nanos(&fk)).as_bytes());
    let cache_dir = models.weights_cache();
    std::fs::create_dir_all(&cache_dir).unwrap();
    let stale_v1 = cache_dir.join(format!("m_coco.{old_v1_key:016x}.f16.folo"));
    std::fs::write(&stale_v1, b"stale v1 f16 without coco_fit").unwrap();

    let meta = read_meta(&src).unwrap();
    let mref = ModelRef::new(model_of("m_coco".into(), "coco".into(), &meta, None, None), src, None);
    let (out_path, _file) = models.derived_weights(&mref, crate::store::WeightsFormat::F16).unwrap();

    assert_ne!(out_path, stale_v1, "v2 cache key must differ from v1");
    assert!(!stale_v1.exists(), "stale v1 cache file must be pruned after regeneration");
    let reopened = folo_nn::io::ModelFile::open(&out_path).unwrap();
    assert_eq!(reopened.metadata().dtype, folo_nn::io::FloatDType::F16);
    assert_eq!(folo_vision::preset::metadata_coco_fit(reopened.metadata()), Some(true));
}
