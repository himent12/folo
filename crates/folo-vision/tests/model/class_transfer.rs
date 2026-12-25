//! End-to-end tests for opt-in semantic class-name partial classification head transfer
//! (`transfer_from_with_options(..., match_classes = true)`) across FOLO v1 and FOLO v2-Iso.

use std::collections::{BTreeMap, HashMap};

use folo_nn::io::{
    BestState, CheckpointParts, ModelFile, RngState, Source, is_class_output, save_checkpoint,
};
use folo_nn::optim::Sgd;
use folo_nn::{DecayKind, LrSchedule, ModelEma, init};
use folo_test_support::TestDir;
use folo_vision::model::{ClassTransferReport, Detector};

use super::*;

fn s(items: &[&str]) -> Vec<String> {
    items.iter().map(|&x| x.to_string()).collect()
}

fn state_f32(m: &dyn Module) -> HashMap<String, (Vec<usize>, Vec<f32>)> {
    m.named_tensors()
        .into_iter()
        .map(|t| (t.name, (t.tensor.dims().to_vec(), t.tensor.to_vec::<f32>().unwrap())))
        .collect()
}

/// Write distinctive deterministic values into every class-output tensor so every `(tensor, class_idx)`
/// row is uniquely identifiable.
fn stamp_class_outputs(m: &dyn Module, offset: f32) {
    let _g = no_grad();
    for (ti, nt) in m.named_tensors().into_iter().enumerate() {
        if !is_class_output(&nt.name) {
            continue;
        }
        let dims = nt.tensor.dims();
        let nc = dims[0];
        let row_len: usize = dims[1..].iter().product();
        let mut vals = Vec::with_capacity(nc * row_len);
        for c in 0..nc {
            for j in 0..row_len {
                vals.push(offset + (ti as f32) * 1000.0 + (c as f32) * 10.0 + (j as f32) * 0.01);
            }
        }
        let stamped = Tensor::from_vec(vals, nt.tensor.shape().clone()).unwrap();
        init::copy_(&nt.tensor, &stamped).unwrap();
    }
}

fn assert_rows_transferred(
    name: &str,
    got: &(Vec<usize>, Vec<f32>),
    fresh: &(Vec<usize>, Vec<f32>),
    src: &(Vec<usize>, Vec<f32>),
    pairs: &[(usize, usize)],
) {
    assert_eq!(got.0, fresh.0, "{name}: shape changed");
    let dst_nc = got.0[0];
    let row_len: usize = got.0[1..].iter().product();
    assert_eq!(src.0[1..], got.0[1..], "{name}: trailing dims mismatch");
    let map: HashMap<usize, usize> = pairs.iter().copied().collect();
    for dst_i in 0..dst_nc {
        let got_row = &got.1[dst_i * row_len..(dst_i + 1) * row_len];
        if let Some(&src_i) = map.get(&dst_i) {
            let want_row = &src.1[src_i * row_len..(src_i + 1) * row_len];
            assert_eq!(got_row, want_row, "{name}: matched dst row {dst_i} <- src row {src_i}");
        } else {
            let fresh_row = &fresh.1[dst_i * row_len..(dst_i + 1) * row_len];
            assert_eq!(got_row, fresh_row, "{name}: unmatched dst row {dst_i} lost fresh init");
        }
    }
}

fn v2_full_cfg(nc: usize, head: HeadMode) -> FoloV2Config {
    let mut cfg = v2_cfg("n", nc);
    cfg.head = head;
    cfg.fdr_loops = 1;
    cfg.fdr_cls_ctx = true;
    cfg.iou_head = true;
    cfg
}

#[test]
fn v2_semantic_class_transfer_o2m_o2o_fdr_and_ema() {
    let dir = TestDir::new("v2-class-transfer");
    let src_classes = s(&["person", "Dinning Table", "Moniter/TV", "Hair Dryer", "Sofa", "zebra"]);
    let dst_classes = s(&["tv", "dining table", "custom_widget", "couch"]);
    // Expected pairs: dst 0 ("tv") <- src 2, dst 1 ("dining table") <- src 1, dst 3 ("couch") <- src 4.
    let pairs = [(0usize, 2usize), (1, 1), (3, 4)];

    for src_head in [HeadMode::O2m, HeadMode::O2o] {
        let mut src = v2_model(v2_full_cfg(src_classes.len(), src_head), Some(11));
        src.set_classes(src_classes.clone()).unwrap();
        stamp_class_outputs(&src, 1.0);
        let src_live = state_f32(&src);

        // Save a full checkpoint with distinct EMA class-output weights.
        let mut ema_shadow = v2_model(v2_full_cfg(src_classes.len(), src_head), Some(12));
        ema_shadow.set_classes(src_classes.clone()).unwrap();
        let ema = ModelEma::with_params(ema_shadow, &src, 0.99, 100.0).unwrap();
        stamp_class_outputs(ema.module(), 50_000.0);
        let src_ema = state_f32(ema.module());

        let opt =
            Sgd::new(folo_nn::optim::StandardGroups::from_module(&src).into_groups(0.01, 0.9, 0.0)).unwrap();
        let sched = LrSchedule::new(DecayKind::Linear, 2, 1, 0.1, 0.0, 0.1, 0.8).unwrap();
        let ckpt_path = dir.join(format!("v2_{}.folo", src_head.as_str()));
        let train_cfg = serde_json::json!({});
        let rng_state = RngState { seed: 0, streams: BTreeMap::new() };
        save_checkpoint(
            &ckpt_path,
            &src.metadata().unwrap(),
            &CheckpointParts {
                model: &src,
                ema: Some(&ema),
                optimizer: &opt,
                schedule: &sched,
                epoch: 1,
                best: BestState::default(),
                train_config: &train_cfg,
                rng: &rng_state,
            },
        )
        .unwrap();
        let file = ModelFile::open(&ckpt_path).unwrap();

        for dst_head in [HeadMode::O2m, HeadMode::O2o] {
            for load_ema in [false, true] {
                let mut dst = v2_model(v2_full_cfg(dst_classes.len(), dst_head), Some(99));
                dst.set_classes(dst_classes.clone()).unwrap();
                // Apply focal bias prior to verify unmatched rows preserve it exactly.
                {
                    let _g = no_grad();
                    for (n, p) in dst.named_parameters() {
                        if n.contains(".cls.") && n.ends_with(".out.bias") {
                            init::constant_(&p, -4.595_12).unwrap();
                        }
                    }
                }
                let fresh = state_f32(&dst);

                let (rep, class_rep) = dst.transfer_from_with_options(&file, load_ema, true).unwrap();
                assert_eq!(rep.source, if load_ema { Source::Ema } else { Source::Model });
                let want_sliced = match (src_head, dst_head) {
                    (HeadMode::O2m, HeadMode::O2m) | (HeadMode::O2o, HeadMode::O2m) => 8, // 6 cls.out + 2 fdr.cls_delta
                    (HeadMode::O2m, HeadMode::O2o) => 14, // + 6 o2o.*.cls.out (alpha_raw keeps fresh init)
                    (HeadMode::O2o, HeadMode::O2o) => 17, // + 3 o2o.*.suppress.alpha_raw
                };
                assert_eq!(
                    class_rep,
                    Some(ClassTransferReport {
                        matched_classes: 3,
                        target_classes: 4,
                        tensors_sliced: want_sliced,
                    }),
                    "src={src_head} dst={dst_head} ema={load_ema}"
                );

                let got = state_f32(&dst);
                let src_map = if load_ema { &src_ema } else { &src_live };
                for (name, got_val) in &got {
                    if !is_class_output(name) {
                        continue;
                    }
                    if src_head == HeadMode::O2m && name.ends_with(".suppress.alpha_raw") {
                        assert_eq!(got_val, &fresh[name], "{name} must keep fresh init from o2m ckpt");
                        continue;
                    }
                    let src_name = if src_map.contains_key(name) {
                        name.clone()
                    } else {
                        // o2m -> o2o fallback for head.o2o.p*.cls.out.{weight,bias}
                        let rest = name.strip_prefix("head.o2o.").unwrap();
                        let (lv, tail) = rest.split_once(".cls.").unwrap();
                        format!("head.cls.{lv}.{tail}")
                    };
                    assert_rows_transferred(name, got_val, &fresh[name], &src_map[&src_name], &pairs);
                }

                // Verify unmatched row 2 retains exact focal bias prior -4.59512.
                for lv in ["p3", "p4", "p5"] {
                    let b = &got[&format!("head.cls.{lv}.out.bias")].1;
                    assert!((b[2] - (-4.595_12)).abs() < 1e-6, "unmatched bias lost focal prior");
                }
            }
        }
    }
}

#[test]
fn v2_365_to_80_objects365_coco_transfer_and_match_classes_off_unchanged() {
    let dir = TestDir::new("v2-365-to-80");
    // Build a realistic 365-class source list containing Objects365 spelling variants for COCO classes.
    let mut src_classes: Vec<String> = (0..365).map(|i| format!("o365_extra_{i}")).collect();
    let o365_variants = [
        (0, "Person"),
        (1, "Bicycle"),
        (2, "Car"),
        (3, "Motorbike"),
        (4, "Aeroplane"),
        (10, "Dinning Table"),
        (13, "Handbag/Satchel"),
        (20, "Moniter/TV"),
        (26, "Bowl/Basin"),
        (30, "Hair Dryer"),
        (40, "Sofa"),
        (50, "pottedplant"),
        (60, "Cellphone"),
        (70, "Wineglass"),
        (90, "Back_Pack"),
        (100, "Hotdog"),
        (104, "Orange/Tangerine"),
        (110, "Doughnut"),
        (119, "Skiboard"),
        (120, "Fridge"),
        (200, "Baseball"), // Must NOT match "sports ball"
    ];
    for (idx, name) in o365_variants {
        src_classes[idx] = name.to_string();
    }

    let mut dst_classes: Vec<String> = (0..80).map(|i| format!("coco_only_{i}")).collect();
    let coco_targets = [
        (0, "person", 0),
        (1, "bicycle", 1),
        (2, "car", 2),
        (3, "motorcycle", 3),
        (4, "airplane", 4),
        (24, "backpack", 90),
        (26, "handbag", 13),
        (30, "skis", 119),
        (40, "wine glass", 70),
        (45, "bowl", 26),
        (49, "orange", 104),
        (52, "hot dog", 100),
        (54, "donut", 110),
        (57, "couch", 40),
        (58, "potted plant", 50),
        (60, "dining table", 10),
        (62, "tv", 20),
        (67, "cell phone", 60),
        (72, "refrigerator", 120),
        (78, "hair drier", 30),
    ];
    for (dst_i, name, _) in coco_targets {
        dst_classes[dst_i] = name.to_string();
    }
    dst_classes[32] = "sports ball".to_string(); // Must remain unmatched!

    let mut pairs: Vec<(usize, usize)> = coco_targets.iter().map(|&(d, _, s_i)| (d, s_i)).collect();
    pairs.sort_by_key(|&(d, _)| d);

    let mut src = v2_model(v2_full_cfg(365, HeadMode::O2m), Some(21));
    src.set_classes(src_classes).unwrap();
    stamp_class_outputs(&src, 7.0);
    let src_snap = state_f32(&src);
    let path = dir.join("o365.folo");
    src.save(&path).unwrap();
    let file = ModelFile::open(&path).unwrap();

    // 1. match_classes = true slices all 8 o2m+FDR class-output tensors cleanly.
    let mut dst_on = v2_model(v2_full_cfg(80, HeadMode::O2m), Some(22));
    dst_on.set_classes(dst_classes.clone()).unwrap();
    let fresh_on = state_f32(&dst_on);
    let (_, cr) = dst_on.transfer_from_with_options(&file, false, true).unwrap();
    assert_eq!(cr, Some(ClassTransferReport { matched_classes: 20, target_classes: 80, tensors_sliced: 8 }));
    let got_on = state_f32(&dst_on);
    for (name, got_val) in &got_on {
        if is_class_output(name) {
            assert_rows_transferred(name, got_val, &fresh_on[name], &src_snap[name], &pairs);
        }
    }

    // 2. match_classes = false leaves all class-output tensors at exact fresh init.
    let mut dst_off = v2_model(v2_full_cfg(80, HeadMode::O2m), Some(22));
    dst_off.set_classes(dst_classes).unwrap();
    let fresh_off = state_f32(&dst_off);
    let (_, cr_off) = dst_off.transfer_from_with_options(&file, false, false).unwrap();
    assert!(cr_off.is_none());
    let got_off = state_f32(&dst_off);
    for (name, got_val) in &got_off {
        if is_class_output(name) {
            assert_eq!(got_val, &fresh_off[name], "{name}: match_classes=false must not modify cls outputs");
        }
    }
}

#[test]
fn same_nc_permuted_and_identical_class_lists_and_v1_transfer() {
    let dir = TestDir::new("same-nc-and-v1");

    // 1. Same class count (4 == 4), permuted + partially overlapping names on FoloV2Model.
    let src_classes = s(&["cat", "dog", "Sofa", "bird"]);
    let dst_permuted = s(&["dog", "couch", "novel_class", "CAT"]);
    let perm_pairs = [(0usize, 1usize), (1, 2), (3, 0)];

    let mut src_v2 = v2_model(v2_full_cfg(4, HeadMode::O2m), Some(31));
    src_v2.set_classes(src_classes.clone()).unwrap();
    stamp_class_outputs(&src_v2, 3.0);
    let src_v2_snap = state_f32(&src_v2);
    let v2_path = dir.join("v2_4cls.folo");
    src_v2.save(&v2_path).unwrap();
    let v2_file = ModelFile::open(&v2_path).unwrap();

    let mut dst_perm = v2_model(v2_full_cfg(4, HeadMode::O2m), Some(32));
    dst_perm.set_classes(dst_permuted).unwrap();
    let fresh_perm = state_f32(&dst_perm);
    let (_, cr_perm) = dst_perm.transfer_from_with_options(&v2_file, false, true).unwrap();
    assert_eq!(
        cr_perm,
        Some(ClassTransferReport { matched_classes: 3, target_classes: 4, tensors_sliced: 8 })
    );
    let got_perm = state_f32(&dst_perm);
    for (name, val) in &got_perm {
        if is_class_output(name) {
            assert_rows_transferred(name, val, &fresh_perm[name], &src_v2_snap[name], &perm_pairs);
        }
    }

    // 2. Identical class list (src_classes == dst_classes): standard full load handles it; tensors_sliced == 0.
    let mut dst_same = v2_model(v2_full_cfg(4, HeadMode::O2m), Some(33));
    dst_same.set_classes(src_classes).unwrap();
    let (_, cr_same) = dst_same.transfer_from_with_options(&v2_file, false, true).unwrap();
    assert_eq!(
        cr_same,
        Some(ClassTransferReport { matched_classes: 4, target_classes: 4, tensors_sliced: 0 })
    );
    let got_same = state_f32(&dst_same);
    for (name, val) in &got_same {
        if is_class_output(name) {
            assert_eq!(val, &src_v2_snap[name], "{name}: identical class list must match source");
        }
    }

    // 3. FoloModel (v1): 6-class o2m & o2o -> 4-class o2o, plus Detector dispatch.
    let v1_src_classes = s(&["person", "Hot_Dog", "Dinning Table", "car", "bus", "truck"]);
    let v1_dst_classes = s(&["dining table", "hot-dog", "unmatched", "person"]);
    let v1_pairs = [(0usize, 2usize), (1, 1), (3, 0)];

    for src_head in ["o2m", "o2o"] {
        let mut src_v1 = FoloModel::with_rng(v1_head_cfg("n", 6, src_head), &mut CoreRng::seed(41)).unwrap();
        src_v1.set_classes(v1_src_classes.clone()).unwrap();
        stamp_class_outputs(&src_v1, 11.0);
        let src_v1_snap = state_f32(&src_v1);
        let v1_path = dir.join(format!("v1_{src_head}.folo"));
        src_v1.save(&v1_path).unwrap();
        let v1_file = ModelFile::open(&v1_path).unwrap();

        let mut dst_v1: Detector =
            FoloModel::with_rng(v1_head_cfg("n", 4, "o2o"), &mut CoreRng::seed(42)).unwrap().into();
        dst_v1.set_classes(v1_dst_classes.clone()).unwrap();
        let fresh_v1 = state_f32(&dst_v1);
        let (_, cr_v1) = dst_v1.transfer_from_with_options(&v1_file, false, true).unwrap();
        assert_eq!(
            cr_v1,
            Some(ClassTransferReport { matched_classes: 3, target_classes: 4, tensors_sliced: 12 })
        );
        let got_v1 = state_f32(&dst_v1);
        for (name, val) in &got_v1 {
            if !is_class_output(name) {
                continue;
            }
            let src_name = if src_v1_snap.contains_key(name) {
                name.clone()
            } else {
                format!("head.cls.{}", name.strip_prefix("head.o2o.cls.").unwrap())
            };
            assert_rows_transferred(name, val, &fresh_v1[name], &src_v1_snap[&src_name], &v1_pairs);
        }
    }

    // 4. FoloModel (v1) folo-n 365 -> 80 where c_cls differs (100 vs 80): weights safely stay at fresh init,
    //    biases [365] -> [80] slice cleanly without panicking or corrupting shapes.
    let mut v1n_src_cls: Vec<String> = (0..365).map(|i| format!("c_{i}")).collect();
    v1n_src_cls[5] = "Dinning Table".into();
    let mut v1n_dst_cls: Vec<String> = (0..80).map(|i| format!("d_{i}")).collect();
    v1n_dst_cls[12] = "dining table".into();
    let mut v1n_src = FoloModel::with_rng(v1_head_cfg("n", 365, "o2m"), &mut CoreRng::seed(51)).unwrap();
    v1n_src.set_classes(v1n_src_cls).unwrap();
    stamp_class_outputs(&v1n_src, 2.0);
    let v1n_src_snap = state_f32(&v1n_src);
    let v1n_path = dir.join("v1n_365.folo");
    v1n_src.save(&v1n_path).unwrap();
    let v1n_file = ModelFile::open(&v1n_path).unwrap();

    let mut v1n_dst = FoloModel::with_rng(v1_head_cfg("n", 80, "o2m"), &mut CoreRng::seed(52)).unwrap();
    v1n_dst.set_classes(v1n_dst_cls).unwrap();
    let v1n_fresh = state_f32(&v1n_dst);
    let (_, cr_v1n) = v1n_dst.transfer_from_with_options(&v1n_file, false, true).unwrap();
    assert_eq!(
        cr_v1n,
        Some(ClassTransferReport { matched_classes: 1, target_classes: 80, tensors_sliced: 3 })
    );
    let v1n_got = state_f32(&v1n_dst);
    for lv in ["p3", "p4", "p5"] {
        let w = format!("head.cls.{lv}.out.weight");
        let b = format!("head.cls.{lv}.out.bias");
        assert_eq!(v1n_got[&w], v1n_fresh[&w], "{w}: mismatched c_cls must stay untouched");
        assert_rows_transferred(&b, &v1n_got[&b], &v1n_fresh[&b], &v1n_src_snap[&b], &[(12, 5)]);
    }
}

#[test]
fn f16_source_to_f32_target_and_same_nc_zero_match_restore() {
    let dir = TestDir::new("class-transfer-f16-and-zero-match");

    // 1. F16 unfused source weights transferred into an F32 model with VOC spelling variants.
    let src_classes =
        s(&["diningtable", "tvmonitor", "Bowl/Basin", "Orange/Tangerine", "Handbag/Satchel", "Skiboard"]);
    let dst_classes = s(&["tv", "dining table", "bowl", "novel"]);
    let pairs = [(0usize, 1usize), (1, 0), (2, 2)];

    let mut src_f16 = v2_model(v2_full_cfg(src_classes.len(), HeadMode::O2m), Some(71));
    src_f16.set_classes(src_classes).unwrap();
    {
        let _g = no_grad();
        let mut cls_i = 0usize;
        for nt in src_f16.named_tensors() {
            if !is_class_output(&nt.name) {
                continue;
            }
            let dims = nt.tensor.dims();
            let nc = dims[0];
            let row_len: usize = dims[1..].iter().product();
            // Exact IEEE-754 f16 values (< 128, multiples of 0.125) so f32 -> f16 -> f32 is exact.
            let mut vals = Vec::with_capacity(nc * row_len);
            for c in 0..nc {
                for j in 0..row_len {
                    vals.push((cls_i as f32) * 8.0 + (c as f32) + ((j % 8) as f32) * 0.125);
                }
            }
            let stamped = Tensor::from_vec(vals, nt.tensor.shape().clone()).unwrap();
            init::copy_(&nt.tensor, &stamped).unwrap();
            cls_i += 1;
        }
    }
    let src_expected = state_f32(&src_f16);
    src_f16.to_dtype(DType::F16).unwrap();
    let f16_path = dir.join("src_f16.folo");
    src_f16.save(&f16_path).unwrap();
    let f16_file = ModelFile::open(&f16_path).unwrap();
    assert_eq!(f16_file.metadata().dtype, folo_nn::io::FloatDType::F16);

    let mut dst_f32 = v2_model(v2_full_cfg(dst_classes.len(), HeadMode::O2m), Some(72));
    dst_f32.set_classes(dst_classes).unwrap();
    assert_eq!(dst_f32.dtype(), DType::F32);
    let fresh_f32 = state_f32(&dst_f32);
    let (_, cr_f16) = dst_f32.transfer_from_with_options(&f16_file, false, true).unwrap();
    assert_eq!(
        cr_f16,
        Some(ClassTransferReport { matched_classes: 3, target_classes: 4, tensors_sliced: 8 })
    );
    let got_f32 = state_f32(&dst_f32);
    for (name, val) in &got_f32 {
        if is_class_output(name) {
            assert_rows_transferred(name, val, &fresh_f32[name], &src_expected[name], &pairs);
        }
    }

    // 2. dst_nc == src_nc with ZERO matched classes exercises restore_class_outputs and preserves
    //    fresh init on every class-output row while still transferring backbone/neck weights.
    let mut src_zero = v2_model(v2_full_cfg(4, HeadMode::O2m), Some(81));
    src_zero.set_classes(s(&["alpha", "beta", "gamma", "delta"])).unwrap();
    stamp_class_outputs(&src_zero, 19.0);
    let src_zero_snap = state_f32(&src_zero);
    let zero_path = dir.join("src_zero.folo");
    src_zero.save(&zero_path).unwrap();
    let zero_file = ModelFile::open(&zero_path).unwrap();

    let mut dst_zero = v2_model(v2_full_cfg(4, HeadMode::O2m), Some(82));
    dst_zero.set_classes(s(&["one", "two", "three", "four"])).unwrap();
    let fresh_zero = state_f32(&dst_zero);
    let (_, cr_zero) = dst_zero.transfer_from_with_options(&zero_file, false, true).unwrap();
    assert_eq!(
        cr_zero,
        Some(ClassTransferReport { matched_classes: 0, target_classes: 4, tensors_sliced: 0 })
    );
    let got_zero = state_f32(&dst_zero);
    assert_eq!(got_zero["backbone.stem.conv.conv.weight"], src_zero_snap["backbone.stem.conv.conv.weight"]);
    for (name, val) in &got_zero {
        if is_class_output(name) {
            assert_eq!(val, &fresh_zero[name], "{name}: zero-match same-nc must preserve fresh init");
        }
    }
}
