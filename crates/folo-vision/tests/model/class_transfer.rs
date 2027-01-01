//! End-to-end tests for opt-in semantic class-name partial classification head transfer
//! (`transfer_from_with_options(..., match_classes = true)`) across FOLO v1 and FOLO v2-Iso.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use folo_nn::io::{
    BestState, CheckpointParts, FileKind, Metadata, ModelFile, RngState, SkipReason, Source, is_class_output,
    safetensors, save_checkpoint,
};
use folo_nn::optim::Sgd;
use folo_nn::{DecayKind, LrSchedule, ModelEma, init};
use folo_test_support::TestDir;
use folo_vision::model::{ClassTransferReport, Detector};

use super::*;

fn s(items: &[&str]) -> Vec<String> {
    items.iter().map(|&x| x.to_string()).collect()
}

type State = HashMap<String, (Vec<usize>, Vec<f32>)>;

/// Class names, and which of them match which classes of the file.
type ClassList<'a> = (&'a [String], &'a [(usize, usize)]);

fn state_f32(m: &dyn Module) -> State {
    m.named_tensors()
        .into_iter()
        .map(|t| (t.name, (t.tensor.dims().to_vec(), t.tensor.to_vec::<f32>().unwrap())))
        .collect()
}

/// Write distinctive deterministic values into every class-output tensor so every `(tensor, class_idx)`
/// row is uniquely identifiable.
fn stamp_class_outputs(m: &dyn Module, offset: f32) {
    stamp_rows(m, |ti, _, c, j| offset + ti as f32 * 1000.0 + c as f32 * 10.0 + j as f32 * 0.01);
}

fn stamp_rows(m: &dyn Module, value: impl Fn(usize, usize, usize, usize) -> f32) {
    let _g = no_grad();
    let outputs = m.named_tensors().into_iter().enumerate().filter(|(_, nt)| is_class_output(&nt.name));
    for (cls_i, (ti, nt)) in outputs.enumerate() {
        let dims = nt.tensor.dims();
        let row_len: usize = dims[1..].iter().product();
        let vals = (0..dims[0] * row_len).map(|i| value(ti, cls_i, i / row_len, i % row_len)).collect();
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
    v2_cfg("n", nc).with_head(head).with_fdr_loops(1).with_fdr_cls_ctx(true).with_iou_head(true)
}

fn named_v2(classes: &[String], head: HeadMode, seed: u64) -> FoloV2Model {
    let mut model = v2_model(v2_full_cfg(classes.len(), head), Some(seed));
    model.set_classes(classes.to_vec()).unwrap();
    model
}

// Plain O2M transfer. An absent mapping disables semantic matching entirely.
fn check_v2_transfer(
    file: &ModelFile,
    src: &State,
    classes: &[String],
    seed: u64,
    pairs: Option<&[(usize, usize)]>,
    expected: Option<ClassTransferReport>,
) -> State {
    let dst = named_v2(classes, HeadMode::O2m, seed);
    assert_eq!(dst.dtype(), DType::F32);
    let fresh = state_f32(&dst);
    let (_, report) = dst.transfer_from_with_options(file, false, pairs.is_some()).unwrap();
    assert_eq!(report, expected, "seed {seed}");
    let got = state_f32(&dst);
    for (name, val) in got.iter().filter(|(n, _)| is_class_output(n)) {
        match pairs {
            None | Some([]) => assert_eq!(val, &fresh[name], "{name}: expected fresh init (seed {seed})"),
            Some(rows) => assert_rows_transferred(name, val, &fresh[name], &src[name], rows),
        }
    }
    got
}

fn save_stamped_model(dir: &TestDir, name: &str, m: &Detector, offset: f32) -> (State, ModelFile) {
    stamp_class_outputs(m, offset);
    let snap = state_f32(m);
    let path = dir.join(name);
    match m {
        Detector::V1(v) => v.save(&path),
        Detector::V2(v) => v.save(&path),
    }
    .unwrap();
    (snap, ModelFile::open(&path).unwrap())
}

fn save_stamped_v2(
    dir: &TestDir,
    name: &str,
    classes: &[String],
    seed: u64,
    offset: f32,
) -> (State, ModelFile) {
    save_stamped_model(dir, name, &named_v2(classes, HeadMode::O2m, seed).into(), offset)
}

fn save_stamped_v1(
    dir: &TestDir,
    name: &str,
    head: &str,
    classes: &[String],
    seed: u64,
    offset: f32,
) -> (State, ModelFile) {
    let mut src =
        FoloModel::with_rng(v1_head_cfg("n", classes.len(), head), &mut CoreRng::seed(seed)).unwrap();
    src.set_classes(classes.to_vec()).unwrap();
    save_stamped_model(dir, name, &src.into(), offset)
}

/// A checkpoint with the live weights of `live` and the weights of `ema`.
fn save_live_and_ema<M: Module>(path: &Path, meta: &Metadata, live: &M, ema: &ModelEma<M>) -> ModelFile {
    let groups = folo_nn::optim::StandardGroups::from_module(live).into_groups(0.01, 0.9, 0.0);
    let parts = CheckpointParts {
        model: live,
        ema: Some(ema),
        optimizer: &Sgd::new(groups).unwrap(),
        schedule: &LrSchedule::new(DecayKind::Linear, 2, 1, 0.1, 0.0, 0.1, 0.8).unwrap(),
        epoch: 1,
        best: BestState::default(),
        train_config: &serde_json::json!({}),
        rng: &RngState { seed: 0, streams: BTreeMap::new() },
    };
    save_checkpoint(path, meta, &parts).unwrap();
    ModelFile::open(path).unwrap()
}

/// Rows copied from as many tensors of the file.
fn report(matched_classes: usize, target_classes: usize, tensors_sliced: usize) -> ClassTransferReport {
    ClassTransferReport {
        matched_classes,
        target_classes,
        tensors_sliced,
        sources_sliced: tensors_sliced,
        tensors_incompatible: 0,
    }
}

#[test]
fn v2_semantic_class_transfer_o2m_o2o_fdr_and_ema() {
    let dir = TestDir::new("v2-class-transfer");
    let src_classes = s(&["person", "Dinning Table", "Moniter/TV", "Hair Dryer", "Sofa", "zebra"]);
    let dst_classes = s(&["tv", "dining table", "custom_widget", "couch"]);
    let pairs = [(0usize, 2usize), (1, 1), (3, 4)];

    for src_head in [HeadMode::O2m, HeadMode::O2o] {
        let src = named_v2(&src_classes, src_head, 11);
        stamp_class_outputs(&src, 1.0);
        let src_live = state_f32(&src);

        let ema = ModelEma::with_params(named_v2(&src_classes, src_head, 12), &src, 0.99, 100.0).unwrap();
        stamp_class_outputs(ema.module(), 50_000.0);
        let src_ema = state_f32(ema.module());

        let path = dir.join(format!("v2_{}.folo", src_head.as_str()));
        let file = save_live_and_ema(&path, &src.metadata().unwrap(), &src, &ema);

        for dst_head in [HeadMode::O2m, HeadMode::O2o] {
            for load_ema in [false, true] {
                let dst = named_v2(&dst_classes, dst_head, 99);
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
                let want = match (src_head, dst_head) {
                    (HeadMode::O2m | HeadMode::O2o, HeadMode::O2m) => report(3, 4, 8),
                    (HeadMode::O2m, HeadMode::O2o) => {
                        ClassTransferReport { sources_sliced: 8, ..report(3, 4, 14) }
                    }
                    (HeadMode::O2o, HeadMode::O2o) => report(3, 4, 17),
                };
                assert_eq!(class_rep, Some(want), "src={src_head} dst={dst_head} ema={load_ema}");

                let got = state_f32(&dst);
                let src_map = if load_ema { &src_ema } else { &src_live };
                for (name, got_val) in got.iter().filter(|(n, _)| is_class_output(n)) {
                    if src_head == HeadMode::O2m && name.ends_with(".suppress.alpha_raw") {
                        assert_eq!(got_val, &fresh[name], "{name} must keep fresh init from o2m ckpt");
                        continue;
                    }
                    let src_name = if src_map.contains_key(name) {
                        name.clone()
                    } else {
                        let (lv, tail) = name.strip_prefix("head.o2o.").unwrap().split_once(".cls.").unwrap();
                        format!("head.cls.{lv}.{tail}")
                    };
                    assert_rows_transferred(name, got_val, &fresh[name], &src_map[&src_name], &pairs);
                }
                for lv in ["p3", "p4", "p5"] {
                    assert!((got[&format!("head.cls.{lv}.out.bias")].1[2] - (-4.595_12)).abs() < 1e-6);
                }
            }
        }
    }
}

#[test]
fn v2_365_to_80_objects365_coco_transfer_and_match_classes_off_unchanged() {
    let dir = TestDir::new("v2-365-to-80");
    let mut src_classes: Vec<String> = (0..365).map(|i| format!("o365_extra_{i}")).collect();
    let mut dst_classes: Vec<String> = (0..80).map(|i| format!("coco_only_{i}")).collect();
    let pairs = [
        (0, "Person", 0, "person"),
        (1, "Bicycle", 1, "bicycle"),
        (2, "Car", 2, "car"),
        (3, "Motorbike", 3, "motorcycle"),
        (4, "Aeroplane", 4, "airplane"),
        (90, "Back_Pack", 24, "backpack"),
        (13, "Handbag/Satchel", 26, "handbag"),
        (119, "Skiboard", 30, "skis"),
        (70, "Wineglass", 40, "wine glass"),
        (26, "Bowl/Basin", 45, "bowl"),
        (104, "Orange/Tangerine", 49, "orange"),
        (100, "Hotdog", 52, "hot dog"),
        (110, "Doughnut", 54, "donut"),
        (40, "Sofa", 57, "couch"),
        (50, "pottedplant", 58, "potted plant"),
        (10, "Dinning Table", 60, "dining table"),
        (20, "Moniter/TV", 62, "tv"),
        (60, "Cellphone", 67, "cell phone"),
        (120, "Fridge", 72, "refrigerator"),
        (30, "Hair Dryer", 78, "hair drier"),
    ]
    .map(|(src, variant, dst, target)| {
        src_classes[src] = variant.into();
        dst_classes[dst] = target.into();
        (dst, src)
    });
    (src_classes[200], dst_classes[32]) = ("Baseball".into(), "sports ball".into());

    let (src_snap, file) = save_stamped_v2(&dir, "o365.folo", &src_classes, 21, 7.0);
    check_v2_transfer(&file, &src_snap, &dst_classes, 22, Some(&pairs), Some(report(20, 80, 8)));
    check_v2_transfer(&file, &src_snap, &dst_classes, 22, None, None);
}

#[test]
fn same_nc_permuted_and_identical_class_lists_and_v1_transfer() {
    let dir = TestDir::new("same-nc-and-v1");

    // 1. Same class count (4 == 4), permuted + partially overlapping names on FoloV2Model.
    let src_classes = s(&["cat", "dog", "Sofa", "bird"]);
    let dst_permuted = s(&["dog", "couch", "novel_class", "CAT"]);
    let perm_pairs = [(0usize, 1usize), (1, 2), (3, 0)];
    let (src_v2_snap, v2_file) = save_stamped_v2(&dir, "v2_4cls.folo", &src_classes, 31, 3.0);

    check_v2_transfer(&v2_file, &src_v2_snap, &dst_permuted, 32, Some(&perm_pairs), Some(report(3, 4, 8)));

    // 2. Identical class list (src_classes == dst_classes): standard full load handles it; tensors_sliced == 0.
    let same = check_v2_transfer(
        &v2_file,
        &src_v2_snap,
        &src_classes,
        33,
        Some(&[(0, 0), (1, 1), (2, 2), (3, 3)]),
        Some(report(4, 4, 0)),
    );
    for (name, val) in same.iter().filter(|(n, _)| is_class_output(n)) {
        assert_eq!(val, &src_v2_snap[name], "{name}: identical class list must match source");
    }

    // 3. FoloModel (v1): 6-class o2m & o2o -> 4-class o2o, plus Detector dispatch.
    let v1_src_classes = s(&["person", "Hot_Dog", "Dinning Table", "car", "bus", "truck"]);
    let v1_dst_classes = s(&["dining table", "hot-dog", "unmatched", "person"]);
    let v1_pairs = [(0usize, 2usize), (1, 1), (3, 0)];

    for src_head in ["o2m", "o2o"] {
        let (src_v1_snap, v1_file) =
            save_stamped_v1(&dir, &format!("v1_{src_head}.folo"), src_head, &v1_src_classes, 41, 11.0);

        let mut dst_v1: Detector =
            FoloModel::with_rng(v1_head_cfg("n", 4, "o2o"), &mut CoreRng::seed(42)).unwrap().into();
        dst_v1.set_classes(v1_dst_classes.clone()).unwrap();
        let fresh_v1 = state_f32(&dst_v1);
        let (_, cr_v1) = dst_v1.transfer_from_with_options(&v1_file, false, true).unwrap();
        let sources_sliced = if src_head == "o2o" { 12 } else { 6 };
        assert_eq!(cr_v1, Some(ClassTransferReport { sources_sliced, ..report(3, 4, 12) }));
        let got_v1 = state_f32(&dst_v1);
        for (name, val) in got_v1.iter().filter(|(n, _)| is_class_output(n)) {
            let src_name = if src_v1_snap.contains_key(name) {
                name.clone()
            } else {
                format!("head.cls.{}", name.strip_prefix("head.o2o.cls.").unwrap())
            };
            assert_rows_transferred(name, val, &fresh_v1[name], &src_v1_snap[&src_name], &v1_pairs);
        }
    }
}

/// A V1 class branch of another width than the file's: no class output is copied, and the report says so. With the
/// file's width, the same classes transfer. Both for live and EMA weights, one and two heads, and every kind of list.
#[test]
fn v1_class_outputs_transfer_only_with_the_class_branch_width_of_the_file() {
    let dir = TestDir::new("v1-class-width");
    let src_classes = s(&["person", "Hot_Dog", "Dinning Table", "car"]);
    let (fewer, reordered) = (s(&["dining table", "new", "person"]), s(&["car", "new", "person", "hot dog"]));
    let lists: [ClassList<'_>; 3] = [
        (&fewer, &[(0, 2), (2, 0)]),
        (&reordered, &[(0, 3), (2, 0), (3, 1)]),
        (&src_classes, &[(0, 0), (1, 1), (2, 2), (3, 3)]),
    ];
    let model = |head: &str, classes: &[String], cls_channels: Option<usize>, seed| {
        let config = ModelConfig { cls_channels, ..v1_head_cfg("n", classes.len(), head) };
        let mut m = FoloModel::with_rng(config, &mut CoreRng::seed(seed)).unwrap();
        m.set_classes(classes.to_vec()).unwrap();
        m
    };
    for (src_head, dst_head) in [("o2m", "o2m"), ("o2m", "o2o"), ("o2o", "o2o")] {
        let src = model(src_head, &src_classes, Some(72), 41);
        stamp_class_outputs(&src, 11.0);
        let ema =
            ModelEma::with_params(model(src_head, &src_classes, Some(72), 43), &src, 0.99, 100.0).unwrap();
        stamp_class_outputs(ema.module(), 50_000.0);
        let path = dir.join(format!("{src_head}-{dst_head}.folo"));
        let file = save_live_and_ema(&path, &src.metadata().unwrap(), &src, &ema);
        let sources = [(false, state_f32(&src)), (true, state_f32(ema.module()))];
        let [outputs, file_outputs] = [dst_head, src_head].map(|head| if head == "o2o" { 12 } else { 6 });

        for ((classes, pairs), (load_ema, source)) in
            lists.iter().flat_map(|l| sources.iter().map(move |s| (*l, s)))
        {
            let case = format!("{src_head} -> {dst_head}, ema {load_ema}, {classes:?}");
            let n = classes.len();

            let dst = model(dst_head, classes, None, 42);
            let fresh = state_f32(&dst);
            let (load, done) = dst.transfer_from_with_options(&file, *load_ema, true).unwrap();
            let none = ClassTransferReport { tensors_incompatible: outputs, ..report(pairs.len(), n, 0) };
            assert_eq!(done, Some(none), "{case}");
            for (name, val) in state_f32(&dst).iter().filter(|(n, _)| is_class_output(n)) {
                assert_eq!(val, &fresh[name], "{case}: {name} must stay fresh");
            }
            assert!(!load.loaded.iter().any(|n| is_class_output(n)), "{case}");
            assert_eq!(load.missing.iter().filter(|n| is_class_output(n)).count(), outputs, "{case}");
            assert_eq!(load.loaded.len() + load.missing.len(), fresh.len(), "{case}");
            // With the same classes, loading alone copies the biases, and they are taken back.
            let alone = load.skipped.iter().filter(|s| s.reason == SkipReason::BiasWithoutWeight);
            let biases = if *classes != src_classes { 0 } else { file_outputs / 2 };
            assert_eq!(alone.filter(|s| s.name.ends_with(".out.bias")).count(), biases, "{case}");
            assert!(load.skipped.is_sorted_by_key(|s| &s.name), "{case}");

            let dst = model(dst_head, classes, Some(72), 42);
            let fresh = state_f32(&dst);
            let (_, done) = dst.transfer_from_with_options(&file, *load_ema, true).unwrap();
            let (copied, sources) = if *classes == src_classes { (0, 0) } else { (outputs, file_outputs) };
            let want = ClassTransferReport { sources_sliced: sources, ..report(pairs.len(), n, copied) };
            assert_eq!(done, Some(want), "{case}");
            for (name, val) in state_f32(&dst).iter().filter(|(n, _)| is_class_output(n)) {
                let from = name.replace("head.o2o.cls.", "head.cls.");
                let from = source.get(name).unwrap_or_else(|| &source[&from]);
                assert_rows_transferred(name, val, &fresh[name], from, pairs);
            }
        }
    }
}

/// V1 and V2 name their O2O outputs differently, so the O2O head of V2 starts from the O2M head of a V1 file, also when
/// that has an O2O head. The class rows do the same.
#[test]
fn a_v2_o2o_head_takes_the_class_outputs_of_a_v1_o2m_head() {
    let dir = TestDir::new("v1-to-v2-class-transfer");
    let (src_classes, other) = (s(&["cat", "dog"]), s(&["dog", "new"]));
    for (width, fits) in [(64, true), (80, false)] {
        let config = ModelConfig { cls_channels: Some(width), ..v1_head_cfg("n", 2, "o2o") };
        let mut src = FoloModel::with_rng(config, &mut CoreRng::seed(51)).unwrap();
        src.set_classes(src_classes.clone()).unwrap();
        let (source, file) = save_stamped_model(&dir, &format!("v1-{width}.folo"), &src.into(), 7.0);
        for (classes, pairs) in [(&src_classes, &[(0, 0), (1, 1)][..]), (&other, &[(0, 1)])] {
            let case = format!("width {width}, {classes:?}");
            let mut dst = v2_model(v2_cfg("n", 2).with_head(HeadMode::O2o), Some(52));
            dst.set_classes(classes.clone()).unwrap();
            let fresh = state_f32(&dst);
            let (load, done) = dst.transfer_from_with_options(&file, false, true).unwrap();
            let same = *classes == src_classes;
            let want = match (fits, same) {
                (true, true) => report(2, 2, 0),
                (true, false) => ClassTransferReport { sources_sliced: 6, ..report(1, 2, 12) },
                (false, _) => ClassTransferReport { tensors_incompatible: 12, ..report(pairs.len(), 2, 0) },
            };
            assert_eq!(done, Some(want), "{case}");
            let got = state_f32(&dst);
            for (name, val) in got.iter().filter(|(n, _)| n.contains(".out.") && is_class_output(n)) {
                let from = match name.strip_prefix("head.o2o.").and_then(|rest| rest.split_once(".cls.")) {
                    Some((level, tail)) => format!("head.cls.{level}.{tail}"),
                    None => name.clone(),
                };
                if fits {
                    assert_rows_transferred(name, val, &fresh[name], &source[&from], pairs);
                } else {
                    assert_eq!(val, &fresh[name], "{case}: {name}: expected fresh init");
                }
                assert_eq!(load.loaded.contains(name), fits && same, "{case}: {name}");
                assert_eq!(load.missing.contains(name), !(fits && same), "{case}: {name}");
            }
        }
    }
}

/// Each class is a row of the weight and of the bias, so a file with only the bias has nothing to copy.
#[test]
fn a_class_bias_stays_fresh_when_the_file_has_no_weight_for_it() {
    let dir = TestDir::new("class-bias-alone");
    let (bias, src_classes) = ("head.cls.p3.out.bias", s(&["cat", "dog"]));
    let meta = Metadata::new(FileKind::Weights, v1_head_cfg("n", 2, "o2m"), src_classes.clone(), 64).unwrap();
    let path = dir.join("bias.folo");
    let tensors = [(bias.to_string(), Tensor::from_vec(vec![2.0f32, 3.0], [2]).unwrap())];
    safetensors::write_file(&path, Some(&meta.to_map()), &tensors).unwrap();
    let file = ModelFile::open(&path).unwrap();
    for (classes, matched, reason) in
        [(src_classes, 2, SkipReason::BiasWithoutWeight), (s(&["dog", "new"]), 1, SkipReason::ClassMismatch)]
    {
        let mut dst = FoloModel::with_rng(v1_head_cfg("n", 2, "o2m"), &mut CoreRng::seed(61)).unwrap();
        dst.set_classes(classes).unwrap();
        let fresh = state_f32(&dst);
        let (load, done) = dst.transfer_from_with_options(&file, false, true).unwrap();
        assert_eq!(done, Some(ClassTransferReport { tensors_incompatible: 1, ..report(matched, 2, 0) }));
        assert_eq!(state_f32(&dst)[bias], fresh[bias]);
        assert!(load.loaded.is_empty() && load.missing.len() == fresh.len());
        assert_eq!(
            load.skipped.iter().map(|s| (s.name.as_str(), &s.reason)).collect::<Vec<_>>(),
            [(bias, &reason)]
        );
    }
}

/// A weights file with the metadata of `whole` and only these tensors.
fn partial_file(whole: &ModelFile, tensors: &[(String, Tensor)]) -> ModelFile {
    let mut bytes = Vec::new();
    safetensors::write(&mut bytes, Some(&whole.metadata().to_map()), tensors).unwrap();
    ModelFile::from_bytes(bytes).unwrap()
}

/// V1 or V2 Nano with both heads, and the names of a class output of its O2M and its O2O head.
fn two_heads(v2: bool, classes: &[String], seed: u64) -> (Detector, [&'static str; 2]) {
    let mut m: Detector = if v2 {
        v2_model(v2_cfg("n", classes.len()).with_head(HeadMode::O2o), Some(seed)).into()
    } else {
        let config = v1_head_cfg("n", classes.len(), "o2o");
        FoloModel::with_rng(config, &mut CoreRng::seed(seed)).unwrap().into()
    };
    m.set_classes(classes.to_vec()).unwrap();
    (m, ["head.cls.p3.out", if v2 { "head.o2o.p3.cls.out" } else { "head.o2o.cls.p3.out" }])
}

/// In a file with parts of both heads, a bias never joins the weight of the other head.
#[test]
fn a_class_bias_comes_from_the_head_that_its_weight_comes_from() {
    let dir = TestDir::new("class-bias-of-another-head");
    let (src_classes, dst_classes) = (s(&["cat", "dog"]), s(&["dog", "new"]));
    for (v2, ema) in [(false, false), (false, true), (true, false), (true, true)] {
        let (src, heads) = two_heads(v2, &src_classes, 71);
        let (source, whole) = save_stamped_model(&dir, &format!("{v2}-{ema}.folo"), &src, 7.0);
        let [o2m_w, o2o_w] = heads.map(|h| format!("{h}.weight"));
        let [o2m_b, o2o_b] = heads.map(|h| format!("{h}.bias"));
        let done = |sliced, sources_sliced, tensors_incompatible| ClassTransferReport {
            sources_sliced,
            tensors_incompatible,
            ..report(1, 2, sliced)
        };
        // What the file has, and where the weight and bias of the O2M and of the O2O head come from.
        let cases = [
            (vec![&o2m_b, &o2o_w], [None, None, Some(&o2o_w), None], done(1, 1, 2)),
            (vec![&o2m_w, &o2o_b], [Some(&o2m_w), None, Some(&o2m_w), None], done(2, 1, 1)),
            (
                vec![&o2m_w, &o2m_b, &o2o_b],
                [Some(&o2m_w), Some(&o2m_b), Some(&o2m_w), Some(&o2m_b)],
                done(4, 2, 0),
            ),
        ];
        for (parts, from, want) in cases {
            let case = format!("v2 {v2}, ema {ema}, {parts:?}");
            let mut tensors: Vec<_> =
                parts.iter().map(|n| (n.to_string(), whole.tensor(n).unwrap())).collect();
            if ema {
                // Each EMA tensor needs a live one. Zeros there show a read of the wrong one.
                let live: Vec<_> =
                    tensors.iter().map(|(n, t)| (n.clone(), t.zeros_like().unwrap())).collect();
                tensors.iter_mut().for_each(|(n, _)| n.insert_str(0, "ema."));
                tensors.extend(live);
            }
            let (dst, _) = two_heads(v2, &dst_classes, 72);
            let fresh = state_f32(&dst);
            let (load, got) =
                dst.transfer_from_with_options(&partial_file(&whole, &tensors), ema, true).unwrap();
            assert_eq!(got, Some(want), "{case}");
            assert_eq!(load.source, if ema { Source::Ema } else { Source::Model }, "{case}");
            let state = state_f32(&dst);
            for (name, from) in [&o2m_w, &o2m_b, &o2o_w, &o2o_b].into_iter().zip(from) {
                match from {
                    Some(from) => {
                        assert_rows_transferred(name, &state[name], &fresh[name], &source[from], &[(0, 1)])
                    }
                    None => assert_eq!(state[name], fresh[name], "{case}: {name}"),
                }
            }
        }
    }
}

/// An O2O bias of another shape was skipped already. Its O2M bias goes back too, and each keeps one reason.
#[test]
fn every_class_bias_without_its_weight_is_skipped_once() {
    let dir = TestDir::new("class-bias-skipped-once");
    let classes = s(&["cat", "dog"]);
    for v2 in [false, true] {
        let (src, heads) = two_heads(v2, &classes, 73);
        let (_, whole) = save_stamped_model(&dir, &format!("{v2}.folo"), &src, 7.0);
        let [o2m, o2o] = heads.map(|h| format!("{h}.bias"));
        let bias = |n: usize| Tensor::from_vec(vec![2.0f32; n], [n]).unwrap();
        let file = partial_file(&whole, &[(o2m.clone(), bias(2)), (o2o.clone(), bias(3))]);
        let (dst, _) = two_heads(v2, &classes, 74);
        let fresh = state_f32(&dst);
        let (load, done) = dst.transfer_from_with_options(&file, false, true).unwrap();
        assert_eq!(done, Some(ClassTransferReport { tensors_incompatible: 2, ..report(2, 2, 0) }));
        let state = state_f32(&dst);
        assert!(state[&o2m] == fresh[&o2m] && state[&o2o] == fresh[&o2o]);
        assert!(load.loaded.is_empty() && load.missing.len() == fresh.len());
        let other_shape = SkipReason::ShapeMismatch { file: vec![3], model: vec![2] };
        assert_eq!(
            load.skipped.iter().map(|s| (&s.name, &s.reason)).collect::<Vec<_>>(),
            [(&o2m, &SkipReason::BiasWithoutWeight), (&o2o, &other_shape)]
        );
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

    let mut src_f16 = named_v2(&src_classes, HeadMode::O2m, 71);
    // Exact f16 values under 128 in steps of 0.125.
    stamp_rows(&src_f16, |_, cls_i, c, j| cls_i as f32 * 8.0 + c as f32 + (j % 8) as f32 * 0.125);
    let src_expected = state_f32(&src_f16);
    src_f16.to_dtype(DType::F16).unwrap();
    let f16_path = dir.join("src_f16.folo");
    src_f16.save(&f16_path).unwrap();
    let f16_file = ModelFile::open(&f16_path).unwrap();
    assert_eq!(f16_file.metadata().dtype, folo_nn::io::FloatDType::F16);

    check_v2_transfer(&f16_file, &src_expected, &dst_classes, 72, Some(&pairs), Some(report(3, 4, 8)));

    // 2. dst_nc == src_nc with ZERO matched classes exercises restore_class_outputs and preserves
    //    fresh init on every class-output row while still transferring backbone/neck weights.
    let (src_zero_snap, zero_file) =
        save_stamped_v2(&dir, "src_zero.folo", &s(&["alpha", "beta", "gamma", "delta"]), 81, 19.0);
    let classes = s(&["one", "two", "three", "four"]);
    let got = check_v2_transfer(&zero_file, &src_zero_snap, &classes, 82, Some(&[]), Some(report(0, 4, 0)));
    let stem = "backbone.stem.conv.conv.weight";
    assert_eq!(got[stem], src_zero_snap[stem]);
}
