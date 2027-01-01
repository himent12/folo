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
use serde_json::json;

use crate::common::{
    Cli, assert_match, assert_omits, insert_meta_keys, save_tiny_model, tiny_model, vu, write_synth_yolo,
};
use crate::pull::cached;
use crate::{save_v1_pair, save_v2_pair, save_world_pair, soup_prov};

fn save_tiny_frontier_v2_model(path: &Path, classes: &[&str], imgsz: u32, seed: u64) {
    let mut cfg = folo_vision::FoloV2Config::new("n", classes.len()).unwrap();
    cfg.head = folo_vision::model::HeadMode::O2o;
    (
        cfg.iou_head,
        cfg.fdr_loops,
        cfg.fdr_cls_ctx,
        cfg.mhc_neck,
        cfg.spatial_pe,
        cfg.area_attn,
        cfg.aifi_layers,
    ) = (true, 1, true, true, true, true, 1);
    let mut m = folo_vision::FoloV2Model::with_rng(cfg, &mut folo_core::rng::Rng::seed(seed)).unwrap();
    m.set_classes(classes.iter().map(|c| (*c).into()).collect()).unwrap();
    m.set_imgsz(imgsz);
    m.save(path).unwrap();
}

fn save_tiny_fused_model(path: &Path, classes: &[&str], imgsz: u32, seed: u64) {
    let mut m = tiny_model(classes, Some(imgsz), seed);
    m.fuse().unwrap();
    m.save(path).unwrap();
}

fn save_tiny_overflow_model(path: &Path, classes: &[&str], imgsz: u32, seed: u64) {
    let m = tiny_model(classes, Some(imgsz), seed);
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

pub(super) fn save_tiny_lut1_init_model(path: &Path) {
    let mut meta = Metadata::new(
        FileKind::Weights,
        ModelConfig::new("n", 2).unwrap(),
        vec!["circle".into(), "square".into()],
        64,
    )
    .unwrap();
    (meta.fused, meta.dtype) = (false, FloatDType::F16);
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
    let mut live = tiny_model(classes, Some(imgsz), live_seed);
    live.set_coco_fit(coco_fit);
    save_with_ema(
        path,
        &live,
        &tiny_model(classes, Some(imgsz), ema_seed),
        tiny_model(classes, Some(imgsz), ema_seed),
    );
}

pub(super) fn save_with_ema(
    path: &Path,
    live: &folo_vision::FoloModel,
    ema_src: &folo_vision::FoloModel,
    shadow: folo_vision::FoloModel,
) {
    let ema = ModelEma::new(shadow, ema_src).unwrap();
    let opt = Sgd::new(StandardGroups::from_module(live).into_groups(0.01, 0.9, 0.0)).unwrap();
    let sched = LrSchedule::new(DecayKind::Linear, 2, 10, 0.01, 0.0, 0.0, 0.8).unwrap();
    let (rng, train, mut meta) = (RngState::default(), json!({"epochs": 1}), live.metadata().unwrap());
    meta.kind = FileKind::Checkpoint;
    let parts = CheckpointParts {
        model: live,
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

#[track_caller]
fn assert_recal_updated_bn_only(plain_path: &Path, recal_path: &Path) {
    let (plain, recal) = (ModelFile::open(plain_path).unwrap(), ModelFile::open(recal_path).unwrap());
    let plain_names = plain.names(Namespace::Model);
    assert_eq!(plain_names, recal.names(Namespace::Model));
    let (mut changed_mean, mut changed_var, mut unchanged_other) = (0usize, 0usize, 0usize);
    for name in plain_names {
        let (a, b) = (
            plain.tensor(name).unwrap().to_vec::<f32>().unwrap(),
            recal.tensor(name).unwrap().to_vec::<f32>().unwrap(),
        );
        if name.ends_with(".bn.running_mean") {
            assert!(b.iter().all(|v| v.is_finite()), "{name} non-finite");
            changed_mean += usize::from(a != b);
        } else if name.ends_with(".bn.running_var") {
            assert!(b.iter().all(|v| v.is_finite() && *v >= 0.0), "{name} invalid var");
            changed_var += usize::from(a != b);
        } else {
            assert_eq!(a, b, "recalibration must not modify `{name}`");
            unchanged_other += 1;
        }
    }
    assert!(changed_mean > 0 && changed_var > 0 && unchanged_other > 0);
}

#[test]
fn weights_soup_cli_json_weighted_and_errors() {
    let t = Cli::new("weights-soup-cli");
    save_v1_pair(&t, ["m1.folo", "m2.folo"], &["cat", "dog"], None, [1, 2]);
    let out = t.join("nested/soup.folo");

    let lines = t.lines("weights soup @m1.folo @m2.folo -o @nested/soup.folo --weights 3,1");
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert_match(
        &lines[0],
        json!({"event": "done", "path": folo_api::json::path(&out), "weights": [0.75, 0.25], "sources": ["model", "model"]}),
    );
    assert_match(&lines[0], json!({"arch": "folo-n", "task": "detect", "use_ema": true, "fused": false}));
    assert!(vu(&lines[0]["bytes"]) > 0 && vu(&lines[0]["tensors"]) > 0);
    assert_omits(
        &lines[0],
        &["recalibrated_layers", "recalibrated_batches", "recalibrated_images", "device"],
    );
    assert!(!soup_prov(&out).0.metadata().fused);

    let rf = t.ok("weights soup @m1.folo @m2.folo -o @soup-fused.folo --no-ema --fuse-bn");
    assert_match(&rf, json!({"fused": true, "use_ema": false}));
    assert!(ModelFile::open(t.join("soup-fused.folo")).unwrap().metadata().fused);

    t.usages(&[
        "weights soup @m1.folo -o @nested/soup.folo",
        "weights soup @m1.folo @m2.folo -o @nested/soup.folo --weights 1,2,3",
        "weights soup @m1.folo @m2.folo -o @nested/soup.folo --weights -1,2",
    ]);
}

#[track_caller]
fn check_v2_recalibration(t: &Cli, stem: &str, a: &str, b: &str, seed: &str) -> folo_vision::Detector {
    t.ok(&format!("weights soup @{a} @{b} -o @{stem}-plain.folo"));
    let r = t.ok(&format!("weights soup @{a} @{b} -o @{stem}-recal.folo --recalibrate-data @ds --recalibrate-batches 1 --batch 2 --device cpu --workers 0 --seed {seed}"));
    assert_match(&r, json!({"arch": "folo2-n", "fused": false}));
    assert!(vu(&r["recalibrated_layers"]) > 0);
    assert_recal_updated_bn_only(
        &t.join(format!("{stem}-plain.folo")),
        &t.join(format!("{stem}-recal.folo")),
    );
    let rf = t.ok(&format!("weights soup @{a} @{b} -o @{stem}-recal-fused.folo --recalibrate-data @ds --recalibrate-batches 1 --batch 2 --device cpu --workers 0 --seed {seed} --fuse-bn"));
    assert_match(&rf, json!({"arch": "folo2-n", "fused": true}));
    folo_vision::Detector::open(t.join(format!("{stem}-recal-fused.folo"))).unwrap()
}

#[test]
fn weights_soup_bn_recalibration_unfused_fused_v2_and_inplace() {
    let t = Cli::new("weights-soup-recal");
    write_synth_yolo(&t.join("ds"), 6, 64, &["circle", "square"], 17, 0.2);
    save_v1_pair(&t, ["m1.folo", "m2.folo"], &["circle", "square"], Some(64), [11, 22]);

    assert_omits(
        &t.ok("weights soup @m1.folo @m2.folo -o @soup-plain.folo"),
        &["recalibrated_layers", "recalibrated_batches", "recalibrated_images", "device"],
    );
    t.ok("weights soup @m1.folo @m2.folo -o @soup-plain-fused.folo --fuse-bn");

    let (code, lines, stderr) = t.run("weights soup @m1.folo @m2.folo -o @soup-recal.folo --recalibrate-data @ds --recalibrate-batches 2 --batch 2 --imgsz 64 --device cpu --workers 0 --seed 5 --format yolo");
    assert_eq!(code, 0, "{stderr}");
    let w1 = json!({"event": "done", "path": folo_api::json::path(t.join("soup-recal.folo")), "arch": "folo-n", "task": "detect"});
    let w2 = json!({"fused": false, "recalibrated_batches": 2, "recalibrated_images": 4, "device": "cpu"});
    assert_match(&lines[0], w1);
    assert_match(&lines[0], w2);
    let recal_layers = vu(&lines[0]["recalibrated_layers"]);
    assert!(recal_layers > 0 && stderr.contains("recalibrated:"), "{stderr}");
    assert_recal_updated_bn_only(&t.join("soup-plain.folo"), &t.join("soup-recal.folo"));

    t.ok("weights soup @m1.folo @m2.folo -o @soup-recal-repeat.folo --recalibrate-data @ds --recalibrate-batches 2 --batch 2 --imgsz 64 --device cpu --workers 0 --seed 5 --format yolo");
    let (a, b) = (
        std::fs::read(t.join("soup-recal.folo")).unwrap(),
        std::fs::read(t.join("soup-recal-repeat.folo")).unwrap(),
    );
    assert_eq!(a, b);

    let (recal_meta, prov) = soup_prov(&t.join("soup-recal.folo"));
    assert!(!recal_meta.metadata().fused);
    assert_match(&prov, json!({"inputs": ["m1.folo", "m2.folo"], "use_ema": true, "fuse_bn": false}));
    let bn_w = json!({"layers": recal_layers, "batches": 2, "images": 4, "imgsz": 64, "batch": 2, "seed": 5});
    assert_match(&prov["bn_recalibrate"], bn_w);

    let rf = t.ok("weights soup @m1.folo @m2.folo -o @soup-recal-fused.folo --recalibrate-data @ds --recalibrate-batches 2 --batch 2 --imgsz 64 --device cpu --workers 0 --seed 5 --fuse-bn");
    let w = json!({"event": "done", "fused": true, "recalibrated_layers": recal_layers, "recalibrated_batches": 2, "recalibrated_images": 4, "device": "cpu"});
    assert_match(&rf, w);
    let (fused_file, fused_prov) = soup_prov(&t.join("soup-recal-fused.folo"));
    assert!(fused_file.metadata().fused);
    assert_match(&fused_prov, json!({"fuse_bn": true, "bn_recalibrate": {"images": 4}}));

    let stem_w = |f: &ModelFile| f.tensor("backbone.stem.conv.weight").unwrap().to_vec::<f32>().unwrap();
    let stem_w_recal = stem_w(&fused_file);
    assert_ne!(stem_w(&ModelFile::open(t.join("soup-plain-fused.folo")).unwrap()), stem_w_recal);
    let mut ref_det = folo_vision::Detector::open(t.join("soup-recal.folo")).unwrap();
    ref_det.fuse().unwrap();
    let ref_w = ref_det.as_v1().unwrap().backbone.stem.conv.weight.to_vec::<f32>().unwrap();
    assert!(
        ref_w.len() == stem_w_recal.len()
            && ref_w.iter().zip(&stem_w_recal).all(|(a, b)| (a - b).abs() < 1e-6)
    );
    assert!(folo_vision::Detector::open(t.join("soup-recal-fused.folo")).unwrap().is_fused());

    save_v2_pair(&t, ["v2_a.folo", "v2_b.folo"], &["circle", "square"], 64, [31, 41]);
    assert!(check_v2_recalibration(&t, "v2", "v2_a.folo", "v2_b.folo", "3").is_fused());

    std::fs::create_dir_all(t.join("inplace")).unwrap();
    std::fs::copy(t.join("m1.folo"), t.join("inplace/m1.folo")).unwrap();
    t.ok("weights soup @inplace/m1.folo @m2.folo -o @inplace/m1.folo --recalibrate-data @ds --recalibrate-batches 1 --batch 2 --device cpu --workers 0");
    assert!(
        cached(&t.join("inplace")) == ["m1.folo"]
            && ModelFile::open(t.join("inplace/m1.folo")).unwrap().metadata().extra.contains_key("folo.soup")
    );
}

#[test]
fn weights_soup_recalibration_frontier_v2_checkpoints_ema_and_coco_fit() {
    let t = Cli::new("weights-soup-recal-frontier");
    write_synth_yolo(&t.join("ds"), 4, 64, &["circle", "square"], 29, 0.25);

    save_tiny_frontier_v2_model(&t.join("fv2_a.folo"), &["circle", "square"], 64, 51);
    save_tiny_frontier_v2_model(&t.join("fv2_b.folo"), &["circle", "square"], 64, 61);
    let fv2_det = check_v2_recalibration(&t, "fv2", "fv2_a.folo", "fv2_b.folo", "9");
    assert!(fv2_det.is_fused() && fv2_det.has_o2o() && fv2_det.has_iou_head());

    save_tiny_checkpoint(&t.join("ckpt_a.folo"), &["circle", "square"], 64, 1, 101, true);
    save_tiny_checkpoint(&t.join("ckpt_b.folo"), &["circle", "square"], 64, 2, 102, true);
    save_tiny_checkpoint(&t.join("ckpt_nofit.folo"), &["circle", "square"], 64, 2, 102, false);

    let re = t.ok("weights soup @ckpt_a.folo @ckpt_b.folo -o @soup-ema.folo --recalibrate-data @ds --recalibrate-batches 1 --batch 2 --device cpu --workers 0");
    assert_match(&re, json!({"use_ema": true, "sources": ["ema", "ema"], "fused": false}));
    let ema_file = ModelFile::open(t.join("soup-ema.folo")).unwrap();
    assert_eq!(ema_file.metadata().extra.get("folo.coco_fit").map(String::as_str), Some("true"));

    let rl = t.ok("weights soup @ckpt_a.folo @ckpt_b.folo -o @soup-live.folo --recalibrate-data @ds --recalibrate-batches 1 --batch 2 --device cpu --workers 0 --no-ema");
    assert_match(&rl, json!({"use_ema": false, "sources": ["model", "model"], "fused": false}));
    let live_file = ModelFile::open(t.join("soup-live.folo")).unwrap();
    assert_eq!(live_file.metadata().extra.get("folo.coco_fit").map(String::as_str), Some("true"));
    assert_ne!(
        ema_file.tensor("backbone.stem.conv.weight").unwrap().to_vec::<f32>().unwrap(),
        live_file.tensor("backbone.stem.conv.weight").unwrap().to_vec::<f32>().unwrap(),
    );

    t.ok("weights soup @ckpt_a.folo @ckpt_nofit.folo -o @soup-mixed-fit.folo --recalibrate-data @ds --recalibrate-batches 1 --batch 2 --device cpu --workers 0 --fuse-bn");
    assert!(
        !ModelFile::open(t.join("soup-mixed-fit.folo"))
            .unwrap()
            .metadata()
            .extra
            .contains_key("folo.coco_fit")
    );
}

#[test]
fn weights_soup_recalibration_errors_and_temp_hygiene() {
    let t = Cli::new("weights-soup-recal-err");
    write_synth_yolo(&t.join("ds"), 4, 64, &["circle", "square"], 19, 0.25);
    write_synth_yolo(&t.join("empty-train-ds"), 2, 64, &["circle", "square"], 23, 1.0);

    save_v1_pair(&t, ["m1.folo", "m2.folo"], &["circle", "square"], Some(64), [1, 2]);
    save_tiny_fused_model(&t.join("f1.folo"), &["circle", "square"], 64, 1);
    save_tiny_fused_model(&t.join("f2.folo"), &["circle", "square"], 64, 2);
    save_world_pair(&t);
    save_tiny_lut1_init_model(&t.join("lut1_init.folo"));
    save_tiny_model(&t.join("quant_unfused.folo"), &["circle", "square"], Some(64), 7);
    insert_meta_keys(&t.join("quant_unfused.folo"), &[("folo.quant", "{}")]);
    std::fs::create_dir_all(t.join("out")).unwrap();

    for extra in [
        "--format yolo",
        "--recalibrate-batches 4",
        "--batch 4",
        "--imgsz 64",
        "--device cpu",
        "--workers 0",
        "--seed 1",
    ] {
        let (code, lines, stderr) =
            t.run(&format!("weights soup @m1.folo @m2.folo -o @out/soup.folo {extra}"));
        assert!(
            code == 2 && lines[0]["error"]["code"] == "usage" && stderr.contains("--recalibrate-data"),
            "{extra}"
        );
    }
    for extra in ["--recalibrate-batches 0", "--batch 0", "--imgsz 32", "--imgsz 65"] {
        t.usage(&format!("weights soup @m1.folo @m2.folo -o @out/soup.folo --recalibrate-data @ds {extra}"));
    }
    let (m1, m2, o) = (t.join("m1.folo"), t.join("m2.folo"), t.join("out/soup.folo"));
    let ps = crate::common::s;
    let args = ["weights", "soup", ps(&m1), ps(&m2), "-o", ps(&o), "--recalibrate-data", "", "--json"];
    crate::common::folo_err(&args, 2, "usage");

    for (needle, inputs, data) in [
        ("LUT-packed", "@lut1_init.folo @m2.folo", "@no-such-dataset"),
        ("quantized", "@quant_unfused.folo @m2.folo", "@no-such-dataset"),
        ("fused", "@f1.folo @f2.folo", "@ds"),
        ("detection", "@w1.folo @w2.folo", "@ds"),
    ] {
        let s = format!("weights soup {inputs} -o @out/soup.folo --recalibrate-data {data} --device cpu");
        t.err_msg(1, "invalid_weights", needle, &s);
    }
    // The second file is broken, and every kind of soup says which one it is.
    let whole = std::fs::read(&m2).unwrap();
    std::fs::write(t.join("broken.folo"), &whole[..whole.len() / 2]).unwrap();
    for kind in ["", "--recalibrate-data @no-such-dataset", "--greedy-data @no-such-dataset"] {
        let with = |second: &str| format!("weights soup @m1.folo @{second} -o @out/soup.folo {kind}");
        t.err_msg(1, "invalid_weights", "broken.folo: ", &with("broken.folo"));
        t.err_msg(3, "model_not_found", "missing.folo", &with("missing.folo"));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let locked = t.join("locked.folo");
            std::fs::write(&locked, &whole).unwrap();
            std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o000)).unwrap();
            // Root reads it anyway.
            if std::fs::File::open(&locked).is_err() {
                t.err_msg(1, "io_error", "locked.folo: ", &with("locked.folo"));
            }
            std::fs::remove_file(&locked).unwrap();
        }
    }
    t.err(
        3,
        "dataset_not_found",
        "weights soup @m1.folo @m2.folo -o @out/soup.folo --recalibrate-data @no-such-dataset --device cpu",
    );
    t.err(
        1,
        "invalid_dataset",
        "weights soup @m1.folo @m2.folo -o @out/soup.folo --recalibrate-data @empty-train-ds --device cpu",
    );

    save_tiny_overflow_model(&t.join("ov1.folo"), &["circle", "square"], 64, 3);
    save_tiny_overflow_model(&t.join("ov2.folo"), &["circle", "square"], 64, 4);
    let protected = std::fs::read(t.join("ov1.folo")).unwrap();
    t.err_msg(1, "invalid_weights", "non-finite", "weights soup @ov1.folo @ov2.folo -o @ov1.folo --recalibrate-data @ds --recalibrate-batches 1 --batch 2 --device cpu --workers 0");
    assert!(std::fs::read(t.join("ov1.folo")).unwrap() == protected && cached(&t.join("out")).is_empty());
}
