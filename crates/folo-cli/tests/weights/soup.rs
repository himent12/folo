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
use crate::{save_v1_pair, save_world_pair, soup_prov};

fn save_tiny_frontier_v2_model(path: &Path, classes: &[&str], imgsz: u32, seed: u64) {
    let cfg = folo_vision::FoloV2Config {
        head: folo_vision::model::HeadMode::O2o,
        iou_head: true,
        fdr_loops: 1,
        fdr_cls_ctx: true,
        mhc_neck: true,
        spatial_pe: true,
        area_attn: true,
        aifi_layers: 1,
        ..folo_vision::FoloV2Config::new("n", classes.len()).unwrap()
    };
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

/// Writes a minimal LUT1-packed unfused weights file for soup rejection tests.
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

/// Saves a minimal checkpoint containing distinct live and EMA weights.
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

#[track_caller]
fn check_v2_recalibration(t: &Cli, stem: &str, a: &str, b: &str, seed: &str) -> folo_vision::Detector {
    let recal = "--recalibrate-data @ds --recalibrate-batches 1 --batch 2 --device cpu --workers 0";
    t.ok(&format!("@{a} @{b} -o @{stem}-plain.folo"));
    let r = t.ok(&format!("@{a} @{b} -o @{stem}-recal.folo {recal} --seed {seed}"));
    assert_match(&r, json!({"arch": "folo2-n", "fused": false}));
    assert!(vu(&r["recalibrated_layers"]) > 0);
    assert_recal_updated_bn_only(
        &t.join(format!("{stem}-plain.folo")),
        &t.join(format!("{stem}-recal.folo")),
    );
    let rf = t.ok(&format!("@{a} @{b} -o @{stem}-recal-fused.folo {recal} --seed {seed} --fuse-bn"));
    assert_match(&rf, json!({"arch": "folo2-n", "fused": true}));
    folo_vision::Detector::open(t.join(format!("{stem}-recal-fused.folo"))).unwrap()
}

#[test]
fn weights_soup_weighted_recal_v2_frontier_ema_and_inplace() {
    let t = Cli::new("weights-soup-e2e").prefix("weights soup");
    let cls = &["circle", "square"];
    write_synth_yolo(&t.join("ds"), 6, 64, cls, 17, 0.2);
    save_v1_pair(&t, ["m1.folo", "m2.folo"], cls, Some(64), [11, 22]);

    // Weighted averaging, `--no-ema --fuse-bn`, and CLI usage errors.
    let out = t.join("nested/soup.folo");
    let rec = t.one("@m1.folo @m2.folo -o @nested/soup.folo --weights 3,1");
    assert_match(
        &rec,
        json!({
            "event": "done", "path": folo_api::json::path(&out), "weights": [0.75, 0.25],
            "sources": ["model", "model"], "arch": "folo-n", "task": "detect", "use_ema": true, "fused": false,
        }),
    );
    assert!(vu(&rec["bytes"]) > 0 && vu(&rec["tensors"]) > 0 && !soup_prov(&out).0.metadata().fused);
    assert_omits(&rec, &["recalibrated_layers", "recalibrated_batches", "recalibrated_images", "device"]);
    assert_match(
        &t.ok("@m1.folo @m2.folo -o @soup-plain-fused.folo --no-ema --fuse-bn"),
        json!({"fused": true, "use_ema": false}),
    );
    assert!(ModelFile::open(t.join("soup-plain-fused.folo")).unwrap().metadata().fused);
    t.usages(&["@m1.folo -o @nested/soup.folo", "@m1.folo @m2.folo -o @nested/soup.folo --weights -1,2"]);

    // BN recalibration: unfused, deterministic `--seed`, provenance, `--fuse-bn` parity, in-place.
    t.ok("@m1.folo @m2.folo -o @soup-plain.folo");
    let recal = "--recalibrate-data @ds --recalibrate-batches 2 --batch 2 --imgsz 64 --device cpu --workers 0 --seed 5";
    let (lines, stderr) = t.both(&format!("@m1.folo @m2.folo -o @soup-recal.folo {recal} --format yolo"));
    let recal_layers = vu(&lines[0]["recalibrated_layers"]);
    assert_match(
        &lines[0],
        json!({"event": "done", "arch": "folo-n", "task": "detect", "fused": false, "recalibrated_batches": 2, "recalibrated_images": 4, "device": "cpu"}),
    );
    assert!(recal_layers > 0 && stderr.contains("recalibrated:"), "{stderr}");
    assert_recal_updated_bn_only(&t.join("soup-plain.folo"), &t.join("soup-recal.folo"));

    t.ok(&format!("@m1.folo @m2.folo -o @soup-recal-repeat.folo {recal} --format yolo"));
    assert_eq!(
        std::fs::read(t.join("soup-recal.folo")).unwrap(),
        std::fs::read(t.join("soup-recal-repeat.folo")).unwrap()
    );
    let (recal_meta, prov) = soup_prov(&t.join("soup-recal.folo"));
    assert!(!recal_meta.metadata().fused);
    assert_match(
        &prov,
        json!({"inputs": ["m1.folo", "m2.folo"], "use_ema": true, "fuse_bn": false, "bn_recalibrate": {"layers": recal_layers, "batches": 2, "images": 4, "imgsz": 64, "batch": 2, "seed": 5}}),
    );

    let rf = t.ok(&format!("@m1.folo @m2.folo -o @soup-recal-fused.folo {recal} --fuse-bn"));
    assert_match(&rf, json!({"fused": true, "recalibrated_layers": recal_layers, "recalibrated_images": 4}));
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

    // In-place overwrite leaves no temp siblings.
    std::fs::create_dir_all(t.join("inplace")).unwrap();
    std::fs::copy(t.join("m1.folo"), t.join("inplace/m1.folo")).unwrap();
    t.ok("@inplace/m1.folo @m2.folo -o @inplace/m1.folo --recalibrate-data @ds --recalibrate-batches 1 --batch 2 --device cpu --workers 0");
    assert!(
        cached(&t.join("inplace")) == ["m1.folo"]
            && ModelFile::open(t.join("inplace/m1.folo")).unwrap().metadata().extra.contains_key("folo.soup")
    );

    // Frontier v2 (`folo2-n` + o2o + iou_head) recalibration & fusion.
    save_tiny_frontier_v2_model(&t.join("fv2_a.folo"), cls, 64, 51);
    save_tiny_frontier_v2_model(&t.join("fv2_b.folo"), cls, 64, 61);
    let fv2 = check_v2_recalibration(&t, "fv2", "fv2_a.folo", "fv2_b.folo", "9");
    assert!(fv2.is_fused() && fv2.has_o2o() && fv2.has_iou_head());

    // Checkpoint `ema.*` vs `--no-ema` and `folo.coco_fit` inheritance.
    save_tiny_checkpoint(&t.join("ckpt_a.folo"), cls, 64, 1, 101, true);
    save_tiny_checkpoint(&t.join("ckpt_b.folo"), cls, 64, 2, 102, true);
    save_tiny_checkpoint(&t.join("ckpt_nofit.folo"), cls, 64, 2, 102, false);
    let ckpt_recal = t
        .sub("@ckpt_a.folo @ckpt_b.folo")
        .suffix("--recalibrate-data @ds --recalibrate-batches 1 --batch 2 --device cpu --workers 0");
    let open = |name: &str, extra: &str, use_ema: bool, src: &str| {
        assert_match(
            &ckpt_recal.ok(&format!("-o @{name} {extra}")),
            json!({"use_ema": use_ema, "sources": [src, src], "fused": false}),
        );
        let f = ModelFile::open(t.join(name)).unwrap();
        assert_eq!(f.metadata().extra.get("folo.coco_fit").map(String::as_str), Some("true"));
        stem_w(&f)
    };
    assert_ne!(open("soup-ema.folo", "", true, "ema"), open("soup-live.folo", "--no-ema", false, "model"));
    t.ok("@ckpt_a.folo @ckpt_nofit.folo -o @soup-mixed-fit.folo --recalibrate-data @ds --recalibrate-batches 1 --batch 2 --device cpu --workers 0 --fuse-bn");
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
    let t = Cli::new("weights-soup-recal-err").prefix("weights soup");
    let cls = &["circle", "square"];
    write_synth_yolo(&t.join("ds"), 4, 64, cls, 19, 0.25);
    write_synth_yolo(&t.join("empty-train-ds"), 2, 64, cls, 23, 1.0);
    save_v1_pair(&t, ["m1.folo", "m2.folo"], cls, Some(64), [1, 2]);
    save_tiny_fused_model(&t.join("f1.folo"), cls, 64, 1);
    save_tiny_fused_model(&t.join("f2.folo"), cls, 64, 2);
    save_world_pair(&t);
    save_tiny_lut1_init_model(&t.join("lut1_init.folo"));
    save_tiny_model(&t.join("quant_unfused.folo"), cls, Some(64), 7);
    insert_meta_keys(&t.join("quant_unfused.folo"), &[("folo.quant", "{}")]);
    std::fs::create_dir_all(t.join("out")).unwrap();

    let base = t.sub("@m1.folo @m2.folo -o @out/soup.folo");
    base.err_msg(2, "usage", "--recalibrate-data", "--recalibrate-batches 4");
    base.sub("--recalibrate-data @ds").usages(&["--recalibrate-batches 0", "--imgsz 65"]);
    assert_eq!(base.run_extra("", &["--recalibrate-data", ""]).0, 2);

    for (needle, inputs, data) in [
        ("LUT-packed", "@lut1_init.folo @m2.folo", "@no-such-dataset"),
        ("quantized", "@quant_unfused.folo @m2.folo", "@no-such-dataset"),
        ("fused", "@f1.folo @f2.folo", "@ds"),
        ("detection", "@w1.folo @w2.folo", "@ds"),
    ] {
        t.err_msg(
            1,
            "invalid_weights",
            needle,
            &format!("{inputs} -o @out/soup.folo --recalibrate-data {data} --device cpu"),
        );
    }

    let whole = std::fs::read(t.join("m2.folo")).unwrap();
    std::fs::write(t.join("broken.folo"), &whole[..whole.len() / 2]).unwrap();
    let s = t.sub("@m1.folo").suffix("-o @out/soup.folo");
    s.err_msg(1, "invalid_weights", "broken.folo: ", "@broken.folo");
    s.err_msg(3, "model_not_found", "missing.folo", "@missing.folo");
    base.errs(&[
        (3, "dataset_not_found", "--recalibrate-data @no-such-dataset --device cpu"),
        (1, "invalid_dataset", "--recalibrate-data @empty-train-ds --device cpu"),
    ]);

    for (name, seed) in [("ov1.folo", 3), ("ov2.folo", 4)] {
        let m = tiny_model(cls, Some(64), seed);
        {
            let _g = folo_core::no_grad();
            for (n, p) in m.named_parameters() {
                if n.ends_with(".conv.weight") {
                    p.mul_scalar_assign(1.0e20).unwrap();
                }
            }
        }
        m.save(t.join(name)).unwrap();
    }
    let protected = std::fs::read(t.join("ov1.folo")).unwrap();
    t.err_msg(1, "invalid_weights", "non-finite", "@ov1.folo @ov2.folo -o @ov1.folo --recalibrate-data @ds --recalibrate-batches 1 --batch 2 --device cpu --workers 0");
    assert!(std::fs::read(t.join("ov1.folo")).unwrap() == protected && cached(&t.join("out")).is_empty());
}
