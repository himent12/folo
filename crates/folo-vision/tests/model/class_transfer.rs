//! Semantic class-name partial classification head transfer (`match_classes = true`) across V1 and V2.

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

type State = HashMap<String, (Vec<usize>, Vec<f32>)>;

fn s(items: &[&str]) -> Vec<String> {
    items.iter().map(|&x| x.to_string()).collect()
}

fn state_f32(m: &dyn Module) -> State {
    m.named_tensors()
        .into_iter()
        .map(|t| (t.name, (t.tensor.dims().to_vec(), t.tensor.to_vec::<f32>().unwrap())))
        .collect()
}

fn stamp_rows(m: &dyn Module, val: impl Fn(usize, usize, usize, usize) -> f32) {
    let _g = no_grad();
    for (ci, (ti, nt)) in
        m.named_tensors().into_iter().enumerate().filter(|(_, nt)| is_class_output(&nt.name)).enumerate()
    {
        let (dims, rl) = (nt.tensor.dims(), nt.tensor.dims()[1..].iter().product::<usize>());
        let v = (0..dims[0] * rl).map(|i| val(ti, ci, i / rl, i % rl)).collect();
        init::copy_(&nt.tensor, &Tensor::from_vec(v, nt.tensor.shape().clone()).unwrap()).unwrap();
    }
}

fn stamp(m: &dyn Module, off: f32) {
    stamp_rows(m, |ti, _, c, j| off + ti as f32 * 1000.0 + c as f32 * 10.0 + j as f32 * 0.01);
}

fn assert_rows(
    name: &str,
    got: &(Vec<usize>, Vec<f32>),
    fresh: &(Vec<usize>, Vec<f32>),
    src: &(Vec<usize>, Vec<f32>),
    pairs: &[(usize, usize)],
) {
    assert_eq!((&got.0, &src.0[1..]), (&fresh.0, &got.0[1..]), "{name}");
    let (dst_nc, rl) = (got.0[0], got.0[1..].iter().product::<usize>());
    let map: HashMap<usize, usize> = pairs.iter().copied().collect();
    for d in 0..dst_nc {
        let want = map.get(&d).map_or(&fresh.1[d * rl..(d + 1) * rl], |&si| &src.1[si * rl..(si + 1) * rl]);
        assert_eq!(&got.1[d * rl..(d + 1) * rl], want, "{name}[{d}]");
    }
}

fn named_v2(classes: &[String], head: HeadMode, seed: u64) -> FoloV2Model {
    let mut m = v2_model(
        v2_cfg("n", classes.len())
            .with_head(head)
            .with_fdr_loops(1)
            .with_fdr_cls_ctx(true)
            .with_iou_head(true),
        Some(seed),
    );
    m.set_classes(classes.to_vec()).unwrap();
    m
}

fn named_v1(head: &str, classes: &[String], cls_ch: Option<usize>, seed: u64) -> FoloModel {
    let mut m = FoloModel::with_rng(
        ModelConfig { cls_channels: cls_ch, ..v1_head_cfg("n", classes.len(), head) },
        &mut CoreRng::seed(seed),
    )
    .unwrap();
    m.set_classes(classes.to_vec()).unwrap();
    m
}

fn save_stamped(dir: &TestDir, name: &str, m: &Detector, off: f32) -> (State, ModelFile) {
    stamp(m, off);
    let (snap, p) = (state_f32(m), dir.join(name));
    match m {
        Detector::V1(v) => v.save(&p),
        Detector::V2(v) => v.save(&p),
    }
    .unwrap();
    (snap, ModelFile::open(&p).unwrap())
}

fn save_live_ema<M: Module>(path: &Path, meta: &Metadata, live: &M, ema: &ModelEma<M>) -> ModelFile {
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

fn rep(matched_classes: usize, target_classes: usize, tensors_sliced: usize) -> ClassTransferReport {
    ClassTransferReport {
        matched_classes,
        target_classes,
        tensors_sliced,
        sources_sliced: tensors_sliced,
        tensors_incompatible: 0,
    }
}

fn v2_o2m_fallback(name: &str) -> String {
    match name.strip_prefix("head.o2o.").and_then(|r| r.split_once(".cls.")) {
        Some((lv, tail)) => format!("head.cls.{lv}.{tail}"),
        None => name.to_string(),
    }
}

fn check_v2(
    file: &ModelFile,
    src: &State,
    classes: &[String],
    seed: u64,
    pairs: Option<&[(usize, usize)]>,
    want: Option<ClassTransferReport>,
) -> State {
    let dst = named_v2(classes, HeadMode::O2m, seed);
    let fresh = state_f32(&dst);
    let (_, got_rep) = dst.transfer_from_with_options(file, false, pairs.is_some()).unwrap();
    assert_eq!(got_rep, want, "seed {seed}");
    let got = state_f32(&dst);
    for (n, v) in got.iter().filter(|(n, _)| is_class_output(n)) {
        match pairs {
            None | Some([]) => assert_eq!(v, &fresh[n], "{n}"),
            Some(rows) => assert_rows(n, v, &fresh[n], &src[n], rows),
        }
    }
    got
}

#[test]
fn v2_v1_and_cross_family_semantic_class_transfer() {
    let dir = TestDir::new("class-transfer");
    // 1. V2 O2M/O2O live & EMA semantic synonym transfer
    let (src_c, dst_c) = (
        s(&["person", "Dinning Table", "Moniter/TV", "Hair Dryer", "Sofa", "zebra"]),
        s(&["tv", "dining table", "custom_widget", "couch"]),
    );
    let pairs = [(0usize, 2usize), (1, 1), (3, 4)];
    for src_head in [HeadMode::O2m, HeadMode::O2o] {
        let src = named_v2(&src_c, src_head, 11);
        stamp(&src, 1.0);
        let src_live = state_f32(&src);
        let ema = ModelEma::with_params(named_v2(&src_c, src_head, 12), &src, 0.99, 100.0).unwrap();
        stamp(ema.module(), 50_000.0);
        let src_ema = state_f32(ema.module());
        let file = save_live_ema(
            &dir.join(format!("v2_{}.folo", src_head.as_str())),
            &src.metadata().unwrap(),
            &src,
            &ema,
        );
        for (dst_head, load_ema) in [(HeadMode::O2m, false), (HeadMode::O2o, true)] {
            let dst = named_v2(&dst_c, dst_head, 99);
            let fresh = state_f32(&dst);
            let (lrep, crep) = dst.transfer_from_with_options(&file, load_ema, true).unwrap();
            assert_eq!(lrep.source, if load_ema { Source::Ema } else { Source::Model });
            let want = match (src_head, dst_head) {
                (_, HeadMode::O2m) => rep(3, 4, 8),
                (HeadMode::O2m, HeadMode::O2o) => ClassTransferReport { sources_sliced: 8, ..rep(3, 4, 14) },
                (HeadMode::O2o, HeadMode::O2o) => rep(3, 4, 17),
            };
            assert_eq!(crep, Some(want));
            let (got, smap) = (state_f32(&dst), if load_ema { &src_ema } else { &src_live });
            for (n, gv) in got.iter().filter(|(n, _)| is_class_output(n)) {
                if src_head == HeadMode::O2m && n.ends_with(".suppress.alpha_raw") {
                    assert_eq!(gv, &fresh[n]);
                } else {
                    let sn = if smap.contains_key(n) { n.clone() } else { v2_o2m_fallback(n) };
                    assert_rows(n, gv, &fresh[n], &smap[&sn], &pairs);
                }
            }
        }
    }

    // 2. O365->COCO synonyms, permuted/identical/zero-match, and F16->F32
    let mut o365: Vec<String> = (0..365).map(|i| format!("o365_{i}")).collect();
    let mut coco: Vec<String> = (0..80).map(|i| format!("coco_{i}")).collect();
    let o365_pairs = [
        (0, "Person", 0, "person"),
        (3, "Motorbike", 3, "motorcycle"),
        (90, "Back_Pack", 24, "backpack"),
        (13, "Handbag/Satchel", 26, "handbag"),
        (119, "Skiboard", 30, "skis"),
        (70, "Wineglass", 40, "wine glass"),
        (26, "Bowl/Basin", 45, "bowl"),
        (104, "Orange/Tangerine", 49, "orange"),
        (100, "Hotdog", 52, "hot dog"),
        (110, "Doughnut", 54, "donut"),
        (40, "Sofa", 57, "couch"),
        (10, "Dinning Table", 60, "dining table"),
        (20, "Moniter/TV", 62, "tv"),
        (60, "Cellphone", 67, "cell phone"),
        (120, "Fridge", 72, "refrigerator"),
        (30, "Hair Dryer", 78, "hair drier"),
    ]
    .map(|(si, sv, di, dv)| {
        o365[si] = sv.into();
        coco[di] = dv.into();
        (di, si)
    });
    (o365[200], coco[32]) = ("Baseball".into(), "sports ball".into());
    let (o365_snap, o365_file) =
        save_stamped(&dir, "o365.folo", &named_v2(&o365, HeadMode::O2m, 21).into(), 7.0);
    check_v2(&o365_file, &o365_snap, &coco, 22, Some(&o365_pairs), Some(rep(16, 80, 8)));
    check_v2(&o365_file, &o365_snap, &coco, 22, None, None);

    let c4 = s(&["cat", "dog", "Sofa", "bird"]);
    let (s4, f4) = save_stamped(&dir, "v2_4.folo", &named_v2(&c4, HeadMode::O2m, 31).into(), 3.0);
    check_v2(
        &f4,
        &s4,
        &s(&["dog", "couch", "novel", "CAT"]),
        32,
        Some(&[(0, 1), (1, 2), (3, 0)]),
        Some(rep(3, 4, 8)),
    );
    check_v2(&f4, &s4, &c4, 33, Some(&[(0, 0), (1, 1), (2, 2), (3, 3)]), Some(rep(4, 4, 0)));
    let zero_got =
        check_v2(&f4, &s4, &s(&["one", "two", "three", "four"]), 82, Some(&[]), Some(rep(0, 4, 0)));
    assert_eq!(zero_got["backbone.stem.conv.conv.weight"], s4["backbone.stem.conv.conv.weight"]);

    let mut f16_m = named_v2(&s(&["diningtable", "tvmonitor", "Bowl/Basin", "Skiboard"]), HeadMode::O2m, 71);
    stamp_rows(&f16_m, |_, ci, c, j| ci as f32 * 8.0 + c as f32 + (j % 8) as f32 * 0.125);
    let f16_exp = state_f32(&f16_m);
    f16_m.to_dtype(DType::F16).unwrap();
    let f16_p = dir.join("f16.folo");
    f16_m.save(&f16_p).unwrap();
    check_v2(
        &ModelFile::open(&f16_p).unwrap(),
        &f16_exp,
        &s(&["tv", "dining table", "bowl", "novel"]),
        72,
        Some(&[(0, 1), (1, 0), (2, 2)]),
        Some(rep(3, 4, 8)),
    );

    // 3. V1 width match/mismatch + V1->V2 cross-family fallback
    let src_v1_c = s(&["person", "Hot_Dog", "Dinning Table", "car"]);
    let reord = s(&["car", "new", "person", "hot dog"]);
    for (sh, dh) in [("o2m", "o2o"), ("o2o", "o2o")] {
        let src = named_v1(sh, &src_v1_c, Some(72), 41);
        stamp(&src, 11.0);
        let ema = ModelEma::with_params(named_v1(sh, &src_v1_c, Some(72), 43), &src, 0.99, 100.0).unwrap();
        stamp(ema.module(), 50_000.0);
        let file = save_live_ema(&dir.join(format!("{sh}-{dh}.folo")), &src.metadata().unwrap(), &src, &ema);
        let smap = state_f32(ema.module());
        let (dst_bad, dst_ok) = (named_v1(dh, &reord, None, 42), named_v1(dh, &reord, Some(72), 42));
        let (fb, fo) = (state_f32(&dst_bad), state_f32(&dst_ok));
        let (load, done) = dst_bad.transfer_from_with_options(&file, true, true).unwrap();
        assert_eq!(done, Some(ClassTransferReport { tensors_incompatible: 12, ..rep(3, 4, 0) }));
        assert!(
            state_f32(&dst_bad).iter().filter(|(n, _)| is_class_output(n)).all(|(n, v)| v == &fb[n])
                && !load.loaded.iter().any(|n| is_class_output(n))
        );
        let (_, ok_done) = dst_ok.transfer_from_with_options(&file, true, true).unwrap();
        assert_eq!(
            ok_done,
            Some(ClassTransferReport { sources_sliced: if sh == "o2o" { 12 } else { 6 }, ..rep(3, 4, 12) })
        );
        for (n, v) in state_f32(&dst_ok).iter().filter(|(n, _)| is_class_output(n)) {
            let from = smap.get(n).unwrap_or_else(|| &smap[&n.replace("head.o2o.cls.", "head.cls.")]);
            assert_rows(n, v, &fo[n], from, &[(0, 3), (2, 0), (3, 1)]);
        }
    }
    let (c2, o2) = (s(&["cat", "dog"]), s(&["dog", "new"]));
    for (width, fits) in [(64, true), (80, false)] {
        let (source, file) = save_stamped(
            &dir,
            &format!("v1w-{width}.folo"),
            &named_v1("o2o", &c2, Some(width), 51).into(),
            7.0,
        );
        let mut dst = v2_model(v2_cfg("n", 2).with_head(HeadMode::O2o), Some(52));
        dst.set_classes(o2.clone()).unwrap();
        let fresh = state_f32(&dst);
        let (_, done) = dst.transfer_from_with_options(&file, false, true).unwrap();
        assert_eq!(
            done,
            Some(if fits {
                ClassTransferReport { sources_sliced: 6, ..rep(1, 2, 12) }
            } else {
                ClassTransferReport { tensors_incompatible: 12, ..rep(1, 2, 0) }
            })
        );
        for (n, v) in state_f32(&dst).iter().filter(|(n, _)| n.contains(".out.") && is_class_output(n)) {
            if fits {
                assert_rows(n, v, &fresh[n], &source[&v2_o2m_fallback(n)], &[(0, 1)]);
            } else {
                assert_eq!(v, &fresh[n]);
            }
        }
    }
}

#[test]
fn class_bias_isolation_and_single_skip_contracts() {
    let dir = TestDir::new("class-bias-contracts");
    let partial = |whole: &ModelFile, ts: &[(String, Tensor)]| {
        let mut bytes = Vec::new();
        safetensors::write(&mut bytes, Some(&whole.metadata().to_map()), ts).unwrap();
        ModelFile::from_bytes(bytes).unwrap()
    };
    let two_heads = |v2: bool, cls: &[String], seed: u64| -> (Detector, [&'static str; 2]) {
        let m: Detector = if v2 {
            let mut m = v2_model(v2_cfg("n", cls.len()).with_head(HeadMode::O2o), Some(seed));
            m.set_classes(cls.to_vec()).unwrap();
            m.into()
        } else {
            named_v1("o2o", cls, None, seed).into()
        };
        (m, ["head.cls.p3.out", if v2 { "head.o2o.p3.cls.out" } else { "head.o2o.cls.p3.out" }])
    };

    // Bias-only file stays fresh
    let (bias, c2) = ("head.cls.p3.out.bias", s(&["cat", "dog"]));
    let meta = Metadata::new(FileKind::Weights, v1_head_cfg("n", 2, "o2m"), c2.clone(), 64).unwrap();
    let bp = dir.join("bias.folo");
    safetensors::write_file(
        &bp,
        Some(&meta.to_map()),
        &[(bias.to_string(), Tensor::from_vec(vec![2.0f32, 3.0], [2]).unwrap())],
    )
    .unwrap();
    let bf = ModelFile::open(&bp).unwrap();
    for (cls, matched, reason) in
        [(c2.clone(), 2, SkipReason::BiasWithoutWeight), (s(&["dog", "new"]), 1, SkipReason::ClassMismatch)]
    {
        let dst = named_v1("o2m", &cls, None, 61);
        let fresh = state_f32(&dst);
        let (load, done) = dst.transfer_from_with_options(&bf, false, true).unwrap();
        assert!(
            done == Some(ClassTransferReport { tensors_incompatible: 1, ..rep(matched, 2, 0) })
                && state_f32(&dst)[bias] == fresh[bias]
                && load.loaded.is_empty()
        );
        assert_eq!(
            load.skipped.iter().map(|s| (s.name.as_str(), &s.reason)).collect::<Vec<_>>(),
            [(bias, &reason)]
        );
    }

    // Cross-head bias isolation (V1/V2 x live/EMA) + single skip reason for mismatched O2O bias
    let dst_c = s(&["dog", "new"]);
    for (v2, ema) in [(false, false), (true, true)] {
        let (src, heads) = two_heads(v2, &c2, 71);
        let (source, whole) = save_stamped(&dir, &format!("{v2}-{ema}.folo"), &src, 7.0);
        let ([o2m_w, o2o_w], [o2m_b, o2o_b]) =
            (heads.map(|h| format!("{h}.weight")), heads.map(|h| format!("{h}.bias")));
        let done = |sl, ss, inc| ClassTransferReport {
            sources_sliced: ss,
            tensors_incompatible: inc,
            ..rep(1, 2, sl)
        };
        for (parts, from, want) in [
            (vec![&o2m_b, &o2o_w], [None, None, Some(&o2o_w), None], done(1, 1, 2)),
            (vec![&o2m_w, &o2o_b], [Some(&o2m_w), None, Some(&o2m_w), None], done(2, 1, 1)),
            (
                vec![&o2m_w, &o2m_b, &o2o_b],
                [Some(&o2m_w), Some(&o2m_b), Some(&o2m_w), Some(&o2m_b)],
                done(4, 2, 0),
            ),
        ] {
            let mut ts: Vec<_> = parts.iter().map(|n| (n.to_string(), whole.tensor(n).unwrap())).collect();
            if ema {
                let live: Vec<_> = ts.iter().map(|(n, t)| (n.clone(), t.zeros_like().unwrap())).collect();
                ts.iter_mut().for_each(|(n, _)| n.insert_str(0, "ema."));
                ts.extend(live);
            }
            let (dst, _) = two_heads(v2, &dst_c, 72);
            let fresh = state_f32(&dst);
            let (load, got) = dst.transfer_from_with_options(&partial(&whole, &ts), ema, true).unwrap();
            assert!(got == Some(want) && load.source == if ema { Source::Ema } else { Source::Model });
            let st = state_f32(&dst);
            for (n, f) in [&o2m_w, &o2m_b, &o2o_w, &o2o_b].into_iter().zip(from) {
                match f {
                    Some(f) => assert_rows(n, &st[n], &fresh[n], &source[f], &[(0, 1)]),
                    None => assert_eq!(st[n], fresh[n]),
                }
            }
        }
        if !ema {
            let file = partial(
                &whole,
                &[(o2m_b.clone(), Tensor::full([2], 2.0)), (o2o_b.clone(), Tensor::full([3], 2.0))],
            );
            let (dst, _) = two_heads(v2, &c2, 74);
            let (load, got) = dst.transfer_from_with_options(&file, false, true).unwrap();
            assert_eq!(got, Some(ClassTransferReport { tensors_incompatible: 2, ..rep(2, 2, 0) }));
            assert_eq!(
                load.skipped.iter().map(|s| (&s.name, &s.reason)).collect::<Vec<_>>(),
                [
                    (&o2m_b, &SkipReason::BiasWithoutWeight),
                    (&o2o_b, &SkipReason::ShapeMismatch { file: vec![3], model: vec![2] })
                ]
            );
        }
    }
}
