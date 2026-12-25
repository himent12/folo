//! `folo weights soup` integration tests: weighted averaging, `--fuse-bn`, opt-in SWA BatchNorm
//! recalibration (`--recalibrate-data`) on v1, `folo2-n`, and Frontier v2, checkpoint `ema.*` vs `--no-ema`,
//! `folo.coco_fit` inheritance, deterministic `--seed` repeatability, and error/temp hygiene.

use std::path::Path;

use folo_nn::io::{
    BestState, CheckpointParts, FileKind, FloatDType, Metadata, ModelConfig, ModelFile, Namespace, RngState,
    pack_lut1_block, safetensors, save_checkpoint,
};
use folo_nn::optim::{Sgd, StandardGroups};
use folo_nn::{DecayKind, EmaState, LrSchedule, ModelEma, Module};
use folo_test_support::TestDir;
use serde_json::{Value, json};

use crate::common::{
    assert_match, edit_folo_meta, folo_cmd, run_cmd_json, save_tiny_model, save_tiny_world, vs,
    write_synth_yolo,
};
use crate::pull::cached;

fn save_tiny_v2_model(path: &Path, classes: &[&str], imgsz: u32, seed: u64) {
    let cfg = folo_vision::FoloV2Config::new("n", classes.len()).unwrap();
    let mut m = folo_vision::FoloV2Model::with_rng(cfg, &mut folo_core::rng::Rng::seed(seed)).unwrap();
    m.set_classes(classes.iter().map(|c| (*c).into()).collect()).unwrap();
    m.set_imgsz(imgsz);
    m.save(path).unwrap();
}

fn save_tiny_frontier_v2_model(path: &Path, classes: &[&str], imgsz: u32, seed: u64) {
    let mut cfg = folo_vision::FoloV2Config::new("n", classes.len()).unwrap();
    cfg.head = folo_vision::model::HeadMode::O2o;
    cfg.iou_head = true;
    cfg.fdr_loops = 1;
    cfg.fdr_cls_ctx = true;
    cfg.mhc_neck = true;
    cfg.spatial_pe = true;
    cfg.area_attn = true;
    cfg.aifi_layers = 1;
    let mut m = folo_vision::FoloV2Model::with_rng(cfg, &mut folo_core::rng::Rng::seed(seed)).unwrap();
    m.set_classes(classes.iter().map(|c| (*c).into()).collect()).unwrap();
    m.set_imgsz(imgsz);
    m.save(path).unwrap();
}

fn save_tiny_fused_model(path: &Path, classes: &[&str], imgsz: u32, seed: u64) {
    let cfg = ModelConfig::new("n", classes.len()).unwrap();
    let mut m = folo_vision::FoloModel::with_rng(cfg, &mut folo_core::rng::Rng::seed(seed)).unwrap();
    m.set_classes(classes.iter().map(|c| (*c).into()).collect()).unwrap();
    m.set_imgsz(imgsz);
    m.fuse().unwrap();
    m.save(path).unwrap();
}

fn save_tiny_overflow_model(path: &Path, classes: &[&str], imgsz: u32, seed: u64) {
    let cfg = ModelConfig::new("n", classes.len()).unwrap();
    let mut m = folo_vision::FoloModel::with_rng(cfg, &mut folo_core::rng::Rng::seed(seed)).unwrap();
    m.set_classes(classes.iter().map(|c| (*c).into()).collect()).unwrap();
    m.set_imgsz(imgsz);
    {
        let _g = folo_core::no_grad();
        for (name, p) in m.named_parameters() {
            if name.ends_with(".conv.weight") {
                p.mul_scalar_assign(1.0e20).unwrap();
            }
        }
    }
    m.save(path).unwrap();
}

fn save_tiny_lut1_init_model(path: &Path) {
    let mut meta = Metadata::new(
        FileKind::Weights,
        ModelConfig::new("n", 2).unwrap(),
        vec!["circle".into(), "square".into()],
        64,
    )
    .unwrap();
    meta.fused = false;
    meta.dtype = FloatDType::F16;
    let mut h = meta.to_map();
    h.remove("folo.fused");
    h.insert("folo.packing".into(), "lut1-init".into());
    let packed = pack_lut1_block(&[0.1, -0.2, 0.3, -0.4, 0.5, -0.6], &[2, 3], 4).unwrap();
    let n = packed.len();
    safetensors::write_file(
        path,
        Some(&h),
        &[("layer.weight".into(), folo_core::Tensor::from_vec(packed, [n]).unwrap())],
    )
    .unwrap();
    let opened = ModelFile::open(path).unwrap();
    assert!(opened.is_packed() && !opened.metadata().fused);
}

fn save_tiny_checkpoint(
    path: &Path,
    classes: &[&str],
    imgsz: u32,
    live_seed: u64,
    ema_seed: u64,
    coco_fit: bool,
) {
    let cfg = ModelConfig::new("n", classes.len()).unwrap();
    let mut live =
        folo_vision::FoloModel::with_rng(cfg.clone(), &mut folo_core::rng::Rng::seed(live_seed)).unwrap();
    live.set_classes(classes.iter().map(|c| (*c).into()).collect()).unwrap();
    live.set_imgsz(imgsz);
    live.set_coco_fit(coco_fit);

    let mut ema_src =
        folo_vision::FoloModel::with_rng(cfg.clone(), &mut folo_core::rng::Rng::seed(ema_seed)).unwrap();
    ema_src.set_classes(classes.iter().map(|c| (*c).into()).collect()).unwrap();
    ema_src.set_imgsz(imgsz);
    let mut shadow = folo_vision::FoloModel::with_rng(cfg, &mut folo_core::rng::Rng::seed(ema_seed)).unwrap();
    shadow.set_classes(classes.iter().map(|c| (*c).into()).collect()).unwrap();
    shadow.set_imgsz(imgsz);
    let ema = ModelEma::new(shadow, &ema_src).unwrap();

    let opt = Sgd::new(StandardGroups::from_module(&live).into_groups(0.01, 0.9, 0.0)).unwrap();
    let sched = LrSchedule::new(DecayKind::Linear, 2, 10, 0.01, 0.0, 0.0, 0.8).unwrap();
    let rng = RngState::default();
    let train = json!({ "epochs": 1 });
    let mut meta = live.metadata().unwrap();
    meta.kind = FileKind::Checkpoint;
    let parts = CheckpointParts {
        model: &live,
        ema: Some(&ema as &dyn EmaState),
        optimizer: &opt,
        schedule: &sched,
        rng: &rng,
        epoch: 1,
        best: BestState::default(),
        train_config: &train,
    };
    save_checkpoint(path, &meta, &parts).unwrap();
}

fn assert_recal_updated_bn_only(plain_path: &Path, recal_path: &Path) {
    let plain = ModelFile::open(plain_path).unwrap();
    let recal = ModelFile::open(recal_path).unwrap();
    let plain_names = plain.names(Namespace::Model);
    let recal_names = recal.names(Namespace::Model);
    assert_eq!(plain_names, recal_names);

    let (mut changed_mean, mut changed_var, mut unchanged_other) = (0usize, 0usize, 0usize);
    for name in plain_names {
        let a = plain.tensor(name).unwrap().to_vec::<f32>().unwrap();
        let b = recal.tensor(name).unwrap().to_vec::<f32>().unwrap();
        if name.ends_with(".bn.running_mean") {
            assert!(b.iter().all(|v| v.is_finite()), "{name} non-finite");
            if a != b {
                changed_mean += 1;
            }
        } else if name.ends_with(".bn.running_var") {
            assert!(b.iter().all(|v| v.is_finite() && *v >= 0.0), "{name} invalid var");
            if a != b {
                changed_var += 1;
            }
        } else {
            assert_eq!(a, b, "recalibration must not modify non-BN-stat tensor `{name}`");
            unchanged_other += 1;
        }
    }
    assert!(changed_mean > 0 && changed_var > 0, "expected BN running stats to update");
    assert!(unchanged_other > 0);
}

#[test]
fn weights_soup_cli_json_weighted_and_errors() {
    let dir = TestDir::new("weights-soup-cli");
    let m1 = dir.join("m1.folo");
    let m2 = dir.join("m2.folo");
    save_tiny_model(&m1, &["cat", "dog"], None, 1);
    save_tiny_model(&m2, &["cat", "dog"], None, 2);
    let out = dir.join("nested").join("soup.folo");

    let (code, lines, stderr) = run_cmd_json(folo_cmd().args([
        "weights",
        "soup",
        m1.to_str().unwrap(),
        m2.to_str().unwrap(),
        "-o",
        out.to_str().unwrap(),
        "--weights",
        "3,1",
        "--json",
    ]));
    assert_eq!(code, 0, "{stderr}");
    assert_eq!(lines.len(), 1, "{lines:?}");
    let rec = &lines[0];
    assert_match(
        rec,
        json!({
            "event": "done",
            "path": folo_api::json::path(&out),
            "weights": [0.75, 0.25],
            "sources": ["model", "model"],
            "arch": "folo-n",
            "task": "detect",
            "use_ema": true,
            "fused": false,
        }),
    );
    assert!(rec["bytes"].as_u64().unwrap() > 0);
    assert!(rec["tensors"].as_u64().unwrap() > 0);
    for omitted in ["recalibrated_layers", "recalibrated_batches", "recalibrated_images", "device"] {
        assert!(rec.get(omitted).is_none(), "uncalibrated soup must omit `{omitted}`: {rec}");
    }

    let opened = ModelFile::open(&out).unwrap();
    assert!(!opened.metadata().fused);
    assert!(opened.metadata().extra.contains_key("folo.soup"));

    // Optional --fuse-bn produces fused inference weights.
    let out_fused = dir.join("soup-fused.folo");
    let (code, lines, stderr) = run_cmd_json(folo_cmd().args([
        "weights",
        "soup",
        m1.to_str().unwrap(),
        m2.to_str().unwrap(),
        "--output",
        out_fused.to_str().unwrap(),
        "--no-ema",
        "--fuse-bn",
        "--json",
    ]));
    assert_eq!(code, 0, "{stderr}");
    assert_eq!(lines[0]["fused"], json!(true));
    assert_eq!(lines[0]["use_ema"], json!(false));
    assert!(ModelFile::open(&out_fused).unwrap().metadata().fused);

    // Usage errors: < 2 inputs, mismatched --weights count, non-positive weight.
    for extra in [
        &[m1.to_str().unwrap(), "-o", out.to_str().unwrap(), "--json"][..],
        &[
            m1.to_str().unwrap(),
            m2.to_str().unwrap(),
            "-o",
            out.to_str().unwrap(),
            "--weights",
            "1,2,3",
            "--json",
        ],
        &[
            m1.to_str().unwrap(),
            m2.to_str().unwrap(),
            "-o",
            out.to_str().unwrap(),
            "--weights",
            "-1,2",
            "--json",
        ],
    ] {
        let (code, lines, _) = run_cmd_json(folo_cmd().args(["weights", "soup"]).args(extra));
        assert_eq!((code, lines[0]["error"]["code"].as_str()), (2, Some("usage")));
    }
}

#[test]
fn weights_soup_bn_recalibration_unfused_fused_v2_and_inplace() {
    let dir = TestDir::new("weights-soup-recal");
    let ds = dir.join("ds");
    write_synth_yolo(&ds, 6, 64, &["circle", "square"], 17, 0.2);

    // 1. FOLO v1 unfused inputs: uncalibrated vs recalibrated unfused vs recalibrated + fused.
    let m1 = dir.join("m1.folo");
    let m2 = dir.join("m2.folo");
    save_tiny_model(&m1, &["circle", "square"], Some(64), 11);
    save_tiny_model(&m2, &["circle", "square"], Some(64), 22);

    let soup_plain = dir.join("soup-plain.folo");
    let (code, lines, stderr) = run_cmd_json(folo_cmd().args([
        "weights",
        "soup",
        m1.to_str().unwrap(),
        m2.to_str().unwrap(),
        "-o",
        soup_plain.to_str().unwrap(),
        "--json",
    ]));
    assert_eq!(code, 0, "{stderr}");
    for k in ["recalibrated_layers", "recalibrated_batches", "recalibrated_images", "device"] {
        assert!(lines[0].get(k).is_none(), "plain soup must omit `{k}`");
    }

    let soup_plain_fused = dir.join("soup-plain-fused.folo");
    let (code, _, stderr) = run_cmd_json(folo_cmd().args([
        "weights",
        "soup",
        m1.to_str().unwrap(),
        m2.to_str().unwrap(),
        "-o",
        soup_plain_fused.to_str().unwrap(),
        "--fuse-bn",
        "--json",
    ]));
    assert_eq!(code, 0, "{stderr}");

    let soup_recal = dir.join("soup-recal.folo");
    let (code, lines, stderr) = run_cmd_json(folo_cmd().args([
        "weights",
        "soup",
        m1.to_str().unwrap(),
        m2.to_str().unwrap(),
        "-o",
        soup_recal.to_str().unwrap(),
        "--recalibrate-data",
        ds.to_str().unwrap(),
        "--format",
        "yolo",
        "--recalibrate-batches",
        "2",
        "--batch",
        "2",
        "--imgsz",
        "64",
        "--device",
        "cpu",
        "--workers",
        "0",
        "--seed",
        "5",
        "--json",
    ]));
    assert_eq!(code, 0, "{stderr}");
    let rec = &lines[0];
    assert_match(
        rec,
        json!({
            "event": "done",
            "path": folo_api::json::path(&soup_recal),
            "arch": "folo-n",
            "task": "detect",
            "fused": false,
            "recalibrated_batches": 2,
            "recalibrated_images": 4,
            "device": "cpu",
        }),
    );
    let recal_layers = rec["recalibrated_layers"].as_u64().unwrap();
    assert!(recal_layers > 0, "{rec}");
    assert!(stderr.contains("recalibrated:"), "{stderr}");
    assert_recal_updated_bn_only(&soup_plain, &soup_recal);

    // Deterministic --seed produces byte-for-byte identical output.
    let soup_recal_repeat = dir.join("soup-recal-repeat.folo");
    let (code, _, stderr) = run_cmd_json(folo_cmd().args([
        "weights",
        "soup",
        m1.to_str().unwrap(),
        m2.to_str().unwrap(),
        "-o",
        soup_recal_repeat.to_str().unwrap(),
        "--recalibrate-data",
        ds.to_str().unwrap(),
        "--format",
        "yolo",
        "--recalibrate-batches",
        "2",
        "--batch",
        "2",
        "--imgsz",
        "64",
        "--device",
        "cpu",
        "--workers",
        "0",
        "--seed",
        "5",
        "--json",
    ]));
    assert_eq!(code, 0, "{stderr}");
    assert_eq!(
        std::fs::read(&soup_recal).unwrap(),
        std::fs::read(&soup_recal_repeat).unwrap(),
        "same --seed must be byte-for-byte reproducible"
    );

    let recal_meta = ModelFile::open(&soup_recal).unwrap();
    assert!(!recal_meta.metadata().fused);
    let soup_prov: Value = serde_json::from_str(&recal_meta.metadata().extra["folo.soup"]).unwrap();
    assert_match(
        &soup_prov,
        json!({
            "inputs": ["m1.folo", "m2.folo"],
            "use_ema": true,
            "fuse_bn": false,
            "bn_recalibrate": {
                "layers": recal_layers,
                "batches": 2,
                "images": 4,
                "imgsz": 64,
                "batch": 2,
                "seed": 5,
            }
        }),
    );

    // Recalibrate + --fuse-bn must fuse AFTER recalibration.
    let soup_recal_fused = dir.join("soup-recal-fused.folo");
    let (code, lines, stderr) = run_cmd_json(folo_cmd().args([
        "weights",
        "soup",
        m1.to_str().unwrap(),
        m2.to_str().unwrap(),
        "-o",
        soup_recal_fused.to_str().unwrap(),
        "--fuse-bn",
        "--recalibrate-data",
        ds.to_str().unwrap(),
        "--recalibrate-batches",
        "2",
        "--batch",
        "2",
        "--imgsz",
        "64",
        "--device",
        "cpu",
        "--workers",
        "0",
        "--seed",
        "5",
        "--json",
    ]));
    assert_eq!(code, 0, "{stderr}");
    assert_match(
        &lines[0],
        json!({
            "event": "done",
            "fused": true,
            "recalibrated_layers": recal_layers,
            "recalibrated_batches": 2,
            "recalibrated_images": 4,
            "device": "cpu",
        }),
    );
    let fused_file = ModelFile::open(&soup_recal_fused).unwrap();
    assert!(fused_file.metadata().fused);
    let fused_prov: Value = serde_json::from_str(&fused_file.metadata().extra["folo.soup"]).unwrap();
    assert_eq!(fused_prov["fuse_bn"], json!(true));
    assert_eq!(fused_prov["bn_recalibrate"]["images"], json!(4));

    let plain_fused_file = ModelFile::open(&soup_plain_fused).unwrap();
    let stem_w_plain = plain_fused_file.tensor("backbone.stem.conv.weight").unwrap().to_vec::<f32>().unwrap();
    let stem_w_recal = fused_file.tensor("backbone.stem.conv.weight").unwrap().to_vec::<f32>().unwrap();
    assert_ne!(
        stem_w_plain, stem_w_recal,
        "recalibrate + --fuse-bn must differ from fusing averaged uncalibrated BN stats"
    );

    // Must match fusing the recalibrated unfused soup directly.
    let mut ref_det = folo_vision::Detector::open(&soup_recal).unwrap();
    ref_det.fuse().unwrap();
    let ref_stem_w = ref_det.as_v1().unwrap().backbone.stem.conv.weight.to_vec::<f32>().unwrap();
    assert_eq!(ref_stem_w.len(), stem_w_recal.len());
    for (a, b) in ref_stem_w.iter().zip(&stem_w_recal) {
        assert!((a - b).abs() < 1e-6, "post-recal fusion mismatch: {a} vs {b}");
    }
    assert!(folo_vision::Detector::open(&soup_recal_fused).unwrap().is_fused());

    // 2. FOLO v2 (`folo2-n`) supports both unfused and post-recalibration `--fuse-bn`.
    let v2_a = dir.join("v2_a.folo");
    let v2_b = dir.join("v2_b.folo");
    save_tiny_v2_model(&v2_a, &["circle", "square"], 64, 31);
    save_tiny_v2_model(&v2_b, &["circle", "square"], 64, 41);

    let v2_plain = dir.join("v2-plain.folo");
    let (code, _, stderr) = run_cmd_json(folo_cmd().args([
        "weights",
        "soup",
        v2_a.to_str().unwrap(),
        v2_b.to_str().unwrap(),
        "-o",
        v2_plain.to_str().unwrap(),
        "--json",
    ]));
    assert_eq!(code, 0, "{stderr}");

    let v2_recal = dir.join("v2-recal.folo");
    let (code, lines, stderr) = run_cmd_json(folo_cmd().args([
        "weights",
        "soup",
        v2_a.to_str().unwrap(),
        v2_b.to_str().unwrap(),
        "-o",
        v2_recal.to_str().unwrap(),
        "--recalibrate-data",
        ds.to_str().unwrap(),
        "--recalibrate-batches",
        "1",
        "--batch",
        "2",
        "--device",
        "cpu",
        "--workers",
        "0",
        "--seed",
        "3",
        "--json",
    ]));
    assert_eq!(code, 0, "{stderr}");
    assert_eq!(lines[0]["arch"], json!("folo2-n"));
    assert_eq!(lines[0]["fused"], json!(false));
    assert!(lines[0]["recalibrated_layers"].as_u64().unwrap() > 0);
    assert_recal_updated_bn_only(&v2_plain, &v2_recal);

    let v2_recal_fused = dir.join("v2-recal-fused.folo");
    let (code, lines, stderr) = run_cmd_json(folo_cmd().args([
        "weights",
        "soup",
        v2_a.to_str().unwrap(),
        v2_b.to_str().unwrap(),
        "-o",
        v2_recal_fused.to_str().unwrap(),
        "--fuse-bn",
        "--recalibrate-data",
        ds.to_str().unwrap(),
        "--recalibrate-batches",
        "1",
        "--batch",
        "2",
        "--device",
        "cpu",
        "--workers",
        "0",
        "--seed",
        "3",
        "--json",
    ]));
    assert_eq!(code, 0, "{stderr}");
    assert_eq!(lines[0]["arch"], json!("folo2-n"));
    assert_eq!(lines[0]["fused"], json!(true));
    assert!(folo_vision::Detector::open(&v2_recal_fused).unwrap().is_fused());

    // 3. In-place overwrite succeeds atomically and leaves no temp files.
    let inplace_dir = dir.join("inplace");
    std::fs::create_dir_all(&inplace_dir).unwrap();
    let inplace = inplace_dir.join("m1.folo");
    std::fs::copy(&m1, &inplace).unwrap();
    let (code, _, stderr) = run_cmd_json(folo_cmd().args([
        "weights",
        "soup",
        inplace.to_str().unwrap(),
        m2.to_str().unwrap(),
        "-o",
        inplace.to_str().unwrap(),
        "--recalibrate-data",
        ds.to_str().unwrap(),
        "--recalibrate-batches",
        "1",
        "--batch",
        "2",
        "--device",
        "cpu",
        "--workers",
        "0",
        "--json",
    ]));
    assert_eq!(code, 0, "{stderr}");
    assert_eq!(cached(&inplace_dir), ["m1.folo"]);
    assert!(ModelFile::open(&inplace).unwrap().metadata().extra.contains_key("folo.soup"));
}

#[test]
fn weights_soup_recalibration_frontier_v2_checkpoints_ema_and_coco_fit() {
    let dir = TestDir::new("weights-soup-recal-frontier");
    let ds = dir.join("ds");
    write_synth_yolo(&ds, 4, 64, &["circle", "square"], 29, 0.25);

    // 1. Frontier v2 (area_attn + aifi_layers + spatial_pe + fdr_loops + fdr_cls_ctx + mhc_neck + iou_head + o2o).
    let fv2_a = dir.join("fv2_a.folo");
    let fv2_b = dir.join("fv2_b.folo");
    save_tiny_frontier_v2_model(&fv2_a, &["circle", "square"], 64, 51);
    save_tiny_frontier_v2_model(&fv2_b, &["circle", "square"], 64, 61);

    let fv2_plain = dir.join("fv2-plain.folo");
    let (code, _, stderr) = run_cmd_json(folo_cmd().args([
        "weights",
        "soup",
        fv2_a.to_str().unwrap(),
        fv2_b.to_str().unwrap(),
        "-o",
        fv2_plain.to_str().unwrap(),
        "--json",
    ]));
    assert_eq!(code, 0, "{stderr}");

    let fv2_recal = dir.join("fv2-recal.folo");
    let (code, lines, stderr) = run_cmd_json(folo_cmd().args([
        "weights",
        "soup",
        fv2_a.to_str().unwrap(),
        fv2_b.to_str().unwrap(),
        "-o",
        fv2_recal.to_str().unwrap(),
        "--recalibrate-data",
        ds.to_str().unwrap(),
        "--recalibrate-batches",
        "1",
        "--batch",
        "2",
        "--device",
        "cpu",
        "--workers",
        "0",
        "--seed",
        "9",
        "--json",
    ]));
    assert_eq!(code, 0, "{stderr}");
    assert_eq!(lines[0]["arch"], json!("folo2-n"));
    assert_eq!(lines[0]["fused"], json!(false));
    assert!(lines[0]["recalibrated_layers"].as_u64().unwrap() > 0);
    assert_recal_updated_bn_only(&fv2_plain, &fv2_recal);

    let fv2_recal_fused = dir.join("fv2-recal-fused.folo");
    let (code, lines, stderr) = run_cmd_json(folo_cmd().args([
        "weights",
        "soup",
        fv2_a.to_str().unwrap(),
        fv2_b.to_str().unwrap(),
        "-o",
        fv2_recal_fused.to_str().unwrap(),
        "--fuse-bn",
        "--recalibrate-data",
        ds.to_str().unwrap(),
        "--recalibrate-batches",
        "1",
        "--batch",
        "2",
        "--device",
        "cpu",
        "--workers",
        "0",
        "--seed",
        "9",
        "--json",
    ]));
    assert_eq!(code, 0, "{stderr}");
    assert_eq!(lines[0]["fused"], json!(true));
    let fv2_det = folo_vision::Detector::open(&fv2_recal_fused).unwrap();
    assert!(fv2_det.is_fused() && fv2_det.has_o2o() && fv2_det.has_iou_head());

    // 2. Checkpoints with distinct live vs `ema.*` weights + `folo.coco_fit` inheritance/stripping.
    let ckpt_a = dir.join("ckpt_a.folo");
    let ckpt_b = dir.join("ckpt_b.folo");
    let ckpt_nofit = dir.join("ckpt_nofit.folo");
    save_tiny_checkpoint(&ckpt_a, &["circle", "square"], 64, 1, 101, true);
    save_tiny_checkpoint(&ckpt_b, &["circle", "square"], 64, 2, 102, true);
    save_tiny_checkpoint(&ckpt_nofit, &["circle", "square"], 64, 2, 102, false);

    let soup_ema = dir.join("soup-ema.folo");
    let (code, lines, stderr) = run_cmd_json(folo_cmd().args([
        "weights",
        "soup",
        ckpt_a.to_str().unwrap(),
        ckpt_b.to_str().unwrap(),
        "-o",
        soup_ema.to_str().unwrap(),
        "--recalibrate-data",
        ds.to_str().unwrap(),
        "--recalibrate-batches",
        "1",
        "--batch",
        "2",
        "--device",
        "cpu",
        "--workers",
        "0",
        "--json",
    ]));
    assert_eq!(code, 0, "{stderr}");
    assert_match(&lines[0], json!({ "use_ema": true, "sources": ["ema", "ema"], "fused": false }));
    let ema_file = ModelFile::open(&soup_ema).unwrap();
    assert_eq!(ema_file.metadata().extra.get("folo.coco_fit").map(String::as_str), Some("true"));

    let soup_live = dir.join("soup-live.folo");
    let (code, lines, stderr) = run_cmd_json(folo_cmd().args([
        "weights",
        "soup",
        ckpt_a.to_str().unwrap(),
        ckpt_b.to_str().unwrap(),
        "-o",
        soup_live.to_str().unwrap(),
        "--no-ema",
        "--recalibrate-data",
        ds.to_str().unwrap(),
        "--recalibrate-batches",
        "1",
        "--batch",
        "2",
        "--device",
        "cpu",
        "--workers",
        "0",
        "--json",
    ]));
    assert_eq!(code, 0, "{stderr}");
    assert_match(&lines[0], json!({ "use_ema": false, "sources": ["model", "model"], "fused": false }));
    let live_file = ModelFile::open(&soup_live).unwrap();
    assert_eq!(live_file.metadata().extra.get("folo.coco_fit").map(String::as_str), Some("true"));
    assert_ne!(
        ema_file.tensor("backbone.stem.conv.weight").unwrap().to_vec::<f32>().unwrap(),
        live_file.tensor("backbone.stem.conv.weight").unwrap().to_vec::<f32>().unwrap(),
        "default EMA soup must differ from --no-ema live soup"
    );

    // Mixed coco_fit (one true, one absent) strips `folo.coco_fit` on recalibrated output.
    let soup_mixed_fit = dir.join("soup-mixed-fit.folo");
    let (code, _, stderr) = run_cmd_json(folo_cmd().args([
        "weights",
        "soup",
        ckpt_a.to_str().unwrap(),
        ckpt_nofit.to_str().unwrap(),
        "-o",
        soup_mixed_fit.to_str().unwrap(),
        "--fuse-bn",
        "--recalibrate-data",
        ds.to_str().unwrap(),
        "--recalibrate-batches",
        "1",
        "--batch",
        "2",
        "--device",
        "cpu",
        "--workers",
        "0",
        "--json",
    ]));
    assert_eq!(code, 0, "{stderr}");
    assert!(!ModelFile::open(&soup_mixed_fit).unwrap().metadata().extra.contains_key("folo.coco_fit"));
}

#[test]
fn weights_soup_recalibration_errors_and_temp_hygiene() {
    let dir = TestDir::new("weights-soup-recal-err");
    let ds = dir.join("ds");
    write_synth_yolo(&ds, 4, 64, &["circle", "square"], 19, 0.25);

    let empty_train_ds = dir.join("empty-train-ds");
    write_synth_yolo(&empty_train_ds, 2, 64, &["circle", "square"], 23, 1.0);

    let m1 = dir.join("m1.folo");
    let m2 = dir.join("m2.folo");
    save_tiny_model(&m1, &["circle", "square"], Some(64), 1);
    save_tiny_model(&m2, &["circle", "square"], Some(64), 2);

    let f1 = dir.join("f1.folo");
    let f2 = dir.join("f2.folo");
    save_tiny_fused_model(&f1, &["circle", "square"], 64, 1);
    save_tiny_fused_model(&f2, &["circle", "square"], 64, 2);

    let w1 = dir.join("w1.folo");
    let w2 = dir.join("w2.folo");
    save_tiny_world(&w1, "arena", false, None, true, 1);
    save_tiny_world(&w2, "arena", false, None, true, 2);

    let lut1 = dir.join("lut1_init.folo");
    save_tiny_lut1_init_model(&lut1);

    let quant1 = dir.join("quant_unfused.folo");
    save_tiny_model(&quant1, &["circle", "square"], Some(64), 7);
    edit_folo_meta(&quant1, |m| {
        m.insert("folo.quant".into(), "{}".into());
    });

    let out_dir = dir.join("out");
    std::fs::create_dir_all(&out_dir).unwrap();
    let out = out_dir.join("soup.folo");
    let missing_ds = dir.join("no-such-dataset");

    // 1. Stray recalibration-only flags without --recalibrate-data must fail with usage (exit 2).
    for extra in [
        ["--format", "yolo"],
        ["--recalibrate-batches", "4"],
        ["--batch", "4"],
        ["--imgsz", "64"],
        ["--device", "cpu"],
        ["--workers", "0"],
        ["--seed", "1"],
    ] {
        let (code, lines, stderr) = run_cmd_json(
            folo_cmd()
                .args([
                    "weights",
                    "soup",
                    m1.to_str().unwrap(),
                    m2.to_str().unwrap(),
                    "-o",
                    out.to_str().unwrap(),
                ])
                .args(extra)
                .arg("--json"),
        );
        assert_eq!((code, lines[0]["error"]["code"].as_str()), (2, Some("usage")), "{extra:?}: {stderr}");
        assert!(stderr.contains("--recalibrate-data"), "{extra:?}: {stderr}");
    }

    // 2. Invalid recalibration flag values (including --imgsz 32) fail cleanly with usage (exit 2).
    for extra in [
        &["--recalibrate-data", ds.to_str().unwrap(), "--recalibrate-batches", "0"][..],
        &["--recalibrate-data", ds.to_str().unwrap(), "--batch", "0"][..],
        &["--recalibrate-data", ds.to_str().unwrap(), "--imgsz", "32"][..],
        &["--recalibrate-data", ds.to_str().unwrap(), "--imgsz", "65"][..],
        &["--recalibrate-data", ""][..],
    ] {
        let (code, lines, stderr) = run_cmd_json(
            folo_cmd()
                .args([
                    "weights",
                    "soup",
                    m1.to_str().unwrap(),
                    m2.to_str().unwrap(),
                    "-o",
                    out.to_str().unwrap(),
                ])
                .args(extra)
                .arg("--json"),
        );
        assert_eq!((code, lines[0]["error"]["code"].as_str()), (2, Some("usage")), "{extra:?}: {stderr}");
    }

    // 3. `lut1-init` and `folo.quant` inputs fail upfront BEFORE touching --recalibrate-data.
    for (bad_in, needle) in [(&lut1, "LUT-packed"), (&quant1, "quantized")] {
        let (code, lines, stderr) = run_cmd_json(folo_cmd().args([
            "weights",
            "soup",
            bad_in.to_str().unwrap(),
            m2.to_str().unwrap(),
            "-o",
            out.to_str().unwrap(),
            "--recalibrate-data",
            missing_ds.to_str().unwrap(),
            "--json",
        ]));
        assert_eq!((code, lines[0]["error"]["code"].as_str()), (1, Some("invalid_weights")), "{stderr}");
        assert!(vs(&lines[0]["error"]["message"]).contains(needle), "{lines:?}");
    }

    // 4. Fused inputs rejected when --recalibrate-data is provided.
    let (code, lines, stderr) = run_cmd_json(folo_cmd().args([
        "weights",
        "soup",
        f1.to_str().unwrap(),
        f2.to_str().unwrap(),
        "-o",
        out.to_str().unwrap(),
        "--recalibrate-data",
        ds.to_str().unwrap(),
        "--device",
        "cpu",
        "--json",
    ]));
    assert_eq!((code, lines[0]["error"]["code"].as_str()), (1, Some("invalid_weights")), "{stderr}");
    assert!(vs(&lines[0]["error"]["message"]).contains("fused"), "{lines:?}");

    // 5. Non-detector inputs rejected when --recalibrate-data is provided.
    let (code, lines, stderr) = run_cmd_json(folo_cmd().args([
        "weights",
        "soup",
        w1.to_str().unwrap(),
        w2.to_str().unwrap(),
        "-o",
        out.to_str().unwrap(),
        "--recalibrate-data",
        ds.to_str().unwrap(),
        "--device",
        "cpu",
        "--json",
    ]));
    assert_eq!((code, lines[0]["error"]["code"].as_str()), (1, Some("invalid_weights")), "{stderr}");
    assert!(vs(&lines[0]["error"]["message"]).contains("detection"), "{lines:?}");

    // 6. Non-existent dataset fails with dataset_not_found (exit 3).
    let (code, lines, stderr) = run_cmd_json(folo_cmd().args([
        "weights",
        "soup",
        m1.to_str().unwrap(),
        m2.to_str().unwrap(),
        "-o",
        out.to_str().unwrap(),
        "--recalibrate-data",
        missing_ds.to_str().unwrap(),
        "--device",
        "cpu",
        "--json",
    ]));
    assert_eq!((code, lines[0]["error"]["code"].as_str()), (3, Some("dataset_not_found")), "{stderr}");

    // 7. Empty train split fails with invalid_dataset (exit 1).
    let (code, lines, stderr) = run_cmd_json(folo_cmd().args([
        "weights",
        "soup",
        m1.to_str().unwrap(),
        m2.to_str().unwrap(),
        "-o",
        out.to_str().unwrap(),
        "--recalibrate-data",
        empty_train_ds.to_str().unwrap(),
        "--device",
        "cpu",
        "--json",
    ]));
    assert_eq!((code, lines[0]["error"]["code"].as_str()), (1, Some("invalid_dataset")), "{stderr}");

    // 8. Non-finite BN recalibration fails closed and leaves existing output untouched.
    let ov1 = dir.join("ov1.folo");
    let ov2 = dir.join("ov2.folo");
    save_tiny_overflow_model(&ov1, &["circle", "square"], 64, 3);
    save_tiny_overflow_model(&ov2, &["circle", "square"], 64, 4);
    let protected_bytes = std::fs::read(&ov1).unwrap();
    let (code, lines, stderr) = run_cmd_json(folo_cmd().args([
        "weights",
        "soup",
        ov1.to_str().unwrap(),
        ov2.to_str().unwrap(),
        "-o",
        ov1.to_str().unwrap(),
        "--recalibrate-data",
        ds.to_str().unwrap(),
        "--recalibrate-batches",
        "1",
        "--batch",
        "2",
        "--device",
        "cpu",
        "--workers",
        "0",
        "--json",
    ]));
    assert_eq!((code, lines[0]["error"]["code"].as_str()), (1, Some("invalid_weights")), "{stderr}");
    assert!(vs(&lines[0]["error"]["message"]).contains("non-finite"), "{lines:?}");
    assert_eq!(
        std::fs::read(&ov1).unwrap(),
        protected_bytes,
        "failed recalibration must not overwrite input"
    );

    // Zero output or stray temp files in out_dir across all failed invocations.
    assert!(cached(&out_dir).is_empty(), "stray files in out_dir: {:?}", cached(&out_dir));
}
