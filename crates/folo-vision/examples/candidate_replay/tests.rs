use super::*;
use folo_core::Tensor;
use folo_test_support::TestDir;
use folo_vision::decode::{decode_boxes, dfl_entropy, make_anchors, side_precisions};
use folo_vision::edges::refine_image_boxes;
use folo_vision::model::HeadMode;
use folo_vision::nms::non_max_suppression_with_inputs;
use folo_vision::{DetectorOutput, HeadOutput, IouKind};
use serde_json::{Value, json};

const IDS: [usize; 2] = [26, 69];
const LOGITS: [[f32; 12]; 2] = [
    [0., 0., 0.7, 0., 0., 2., 0., 0., 2., 0., 0., 0.7],
    [0., 0., -0.5, 0., 0., -2., 0., 0., -2., 0., 0., -0.5],
];
const IOU: [f32; 2] = [1.25, -0.5];
const ANCHOR_BYTES: usize = (12 + LOGITS[0].len()) * 4;

fn boxes(margin: u32) -> [Xyxy; 2] {
    let mut grid = make_anchors(64, 64, &[8, 16, 32], 0.5);
    grid.dfl_margin = margin;
    let mut rows = vec![0.; grid.len() * 12];
    for (id, logits) in IDS.into_iter().zip(LOGITS) {
        rows[id * 12..(id + 1) * 12].copy_from_slice(&logits);
    }
    let decoded = decode_boxes(&rows, &grid, 3);
    IDS.map(|id| decoded[id])
}

fn source() -> (folo_data::Image, Letterbox) {
    let mut image = folo_data::Image::new(51, 27, [0, 0, 0]);
    for (i, v) in image.data.iter_mut().enumerate() {
        *v = (i * 37) as u8;
    }
    (image, Letterbox::compute(51, 27, 64, 64, &Default::default()))
}

fn fixture(dir: &Path) -> Options {
    fixture_with_margin(dir, 0)
}

fn fixture_with_margin(dir: &Path, margin: u32) -> Options {
    let (image, lb) = source();
    let write = |file: &str, value: Value| fs::write(dir.join(file), value.to_string()).unwrap();
    write(
        "dump.json",
        json!({
            "imgsz":64, "reg_max":3, "anchor_words":24, "num_classes":2, "classes":["cat","dog"],
            "conf":0.001, "iou_alpha":0, "has_iou_head":true, "input":true, "aug":null, "dfl_margin":margin,
            "images":1, "anchor_records":2, "pair_records":3, "levels":[
                {"stride":8,"height":8,"width":8,"start":0},
                {"stride":16,"height":4,"width":4,"start":64},
                {"stride":32,"height":2,"width":2,"start":80}]
        }),
    );
    write(
        "images.jsonl",
        json!({
            "index":0, "file":"sample.jpg", "orig":lb.orig, "ratio":lb.ratio, "pad":lb.pad,
            "anchor_start":0, "anchors":2, "pair_start":0, "pairs":3
        }),
    );
    write(
        "split.json",
        json!({
            "images":[{"id":95,"file_name":"sample.jpg","width":51,"height":27}],
            "categories":[{"id":3,"name":"dog"},{"id":42,"name":"cat"}]
        }),
    );
    let mut anchors = Vec::new();
    let decoded = boxes(margin);
    for (i, (id, score)) in IDS.into_iter().zip([0.8f32, 0.7]).enumerate() {
        let b = decoded[i].to_array();
        anchors.extend([id as u32, score.to_bits(), IOU[i].to_bits(), 0]);
        anchors.extend(b.into_iter().chain(lb.unmap_xyxy(b)).chain(LOGITS[i]).map(f32::to_bits));
    }
    let pairs = [0, 0, 0.8f32.to_bits(), 0, 1, 0.4f32.to_bits(), 1, 0, 0.7f32.to_bits()];
    fs::write(dir.join("anchors.bin"), anchors.into_iter().flat_map(u32::to_le_bytes).collect::<Vec<_>>())
        .unwrap();
    fs::write(dir.join("pairs.bin"), pairs.into_iter().flat_map(u32::to_le_bytes).collect::<Vec<_>>())
        .unwrap();
    let canvas = lb.apply(&image, 114);
    let planar: Vec<_> = (0..3).flat_map(|i| canvas.data[i..].iter().step_by(3).copied()).collect();
    fs::write(dir.join("input.bin"), planar).unwrap();
    parse(
        [
            "--dump",
            dir.to_str().unwrap(),
            "--annotations",
            dir.join("split.json").to_str().unwrap(),
            "--out",
            dir.join("result.json").to_str().unwrap(),
            "--iou-rank-blend",
            "0.2",
        ]
        .into_iter()
        .map(String::from),
    )
    .unwrap()
}

#[test]
fn matches_dense_multilabel_validation_with_and_without_edges() {
    let dir = TestDir::new("replay");
    let mut opts = fixture(&dir);
    let (image, lb) = source();
    let strides = [8., 16.];
    let precision: [_; 2] = std::array::from_fn(|i| side_precisions(&LOGITS[i], 3, strides[i]));
    let entropy = LOGITS.map(|row| dfl_entropy(&row, 3));
    let inputs = DflInputs {
        precision: Some(&precision),
        entropy: Some(&entropy),
        strides: Some(&strides),
        iou_logits: Some(&IOU),
        ..Default::default()
    };
    let mut expected = non_max_suppression_with_inputs(&boxes(0), &[0.8, 0.4, 0.7, 0.], inputs, 2, &opts.nms);
    assert_eq!(expected.len(), 2);
    for edges in [false, true] {
        opts.refine_edges = edges;
        if edges {
            let before = expected.clone();
            refine_image_boxes(&image, &lb, &mut expected);
            assert_ne!(expected, before);
        }
        let mut out = Vec::new();
        replay(&opts, &mut out).unwrap();
        let got: Vec<Value> = serde_json::from_slice(&out).unwrap();
        assert_eq!(got.len(), expected.len());
        for (row, d) in got.iter().zip(&expected) {
            let [x, y, x2, y2] = lb.unmap_xyxy(d.bbox.to_array()).map(f64::from);
            assert_eq!(row["image_id"], 95);
            assert_eq!(row["category_id"], [42, 3][d.class as usize]);
            assert_eq!(row["score"].as_f64().unwrap() as f32, d.score);
            for (i, value) in [x, y, x2 - x, y2 - y].into_iter().enumerate() {
                assert!((row["bbox"][i].as_f64().unwrap() - value).abs() < 1e-12);
            }
        }
    }
    opts.nms.conf = 0.8;
    run(&opts).unwrap();
    assert_eq!(fs::read_to_string(opts.out).unwrap().trim(), "[\n]");
}

#[test]
fn legacy_headers_keep_their_original_capabilities() {
    let dir = TestDir::new("legacy-candidates");
    let mut opts = fixture(&dir);
    let path = dir.join("dump.json");
    let mut h: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    for key in ["iou_alpha", "has_iou_head", "input", "aug", "dfl_margin"] {
        h.as_object_mut().unwrap().remove(key);
    }
    fs::write(&path, h.to_string()).unwrap();
    fs::remove_file(dir.join("input.bin")).unwrap();
    let mut data = fs::read(dir.join("anchors.bin")).unwrap();
    let (rows, tail) = data.as_chunks_mut::<ANCHOR_BYTES>();
    assert!(tail.is_empty());
    for row in rows {
        row[8..12].fill(0);
    }
    fs::write(dir.join("anchors.bin"), data).unwrap();
    assert!(replay(&opts, Vec::new()).is_err()); // No raw IoU logits for blending.
    opts.nms.iou_rank_blend = 0.;
    replay(&opts, Vec::new()).unwrap();
    opts.refine_edges = true;
    assert!(replay(&opts, Vec::new()).is_err());
    opts.refine_edges = false;
    h["has_iou_head"] = json!(true);
    fs::write(path, h.to_string()).unwrap();
    assert!(replay(&opts, Vec::new()).is_err());
}

#[test]
fn validates_the_same_dfl_margin_across_the_dump() {
    let dir = TestDir::new("candidate-margin");
    let opts = fixture_with_margin(&dir, 2);
    replay(&opts, Vec::new()).unwrap();
    let path = dir.join("dump.json");
    let mut h: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    h["dfl_margin"] = json!(0);
    fs::write(&path, h.to_string()).unwrap();
    assert!(replay(&opts, Vec::new()).is_err());
    h.as_object_mut().unwrap().remove("dfl_margin");
    fs::write(&path, h.to_string()).unwrap();
    replay(&opts, Vec::new()).unwrap();
    let prior = fs::read(dir.join("anchors.bin")).unwrap();
    fixture_with_margin(&dir, 3);
    let mut other = fs::read(dir.join("anchors.bin")).unwrap();
    other[..ANCHOR_BYTES].copy_from_slice(&prior[..ANCHOR_BYTES]);
    fs::write(dir.join("anchors.bin"), other).unwrap();
    fs::write(path, h.to_string()).unwrap();
    assert!(replay(&opts, Vec::new()).is_err());
}

#[test]
fn rejects_incompatible_dumps_and_split_metadata() {
    let dir = TestDir::new("replay");
    for (file, field, value) in [
        ("dump.json", "conf", json!(0.01)),
        ("dump.json", "aug", json!(0)),
        ("dump.json", "input", json!(false)),
        ("dump.json", "has_iou_head", json!(false)),
        ("dump.json", "iou_alpha", json!(0.2)),
        ("dump.json", "anchor_words", json!(1)),
        ("dump.json", "dfl_margin", json!(5)),
        ("images.jsonl", "pad", json!([1, 2])),
        ("images.jsonl", "pair_start", json!(1)),
        ("images.jsonl", "targets", json!([])),
        ("images.jsonl", "file", json!("wrong.jpg")),
        ("split.json", "categories", json!([{"id":1,"name":"dog"},{"id":1,"name":"cat"}])),
        ("split.json", "images", json!([])),
    ] {
        let mut opts = fixture(&dir);
        opts.refine_edges = true;
        let path = dir.join(file);
        let mut object: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        object[field] = value;
        fs::write(path, object.to_string()).unwrap();
        assert!(run(&opts).is_err(), "{file} {field}");
        assert!(!opts.out.exists());
    }
}

#[test]
fn rejects_corruption_and_preserves_inputs() {
    let dir = TestDir::new("replay");
    for file in ["anchors.bin", "pairs.bin", "input.bin", "images.jsonl"] {
        let opts = fixture(&dir);
        fs::write(dir.join(file), []).unwrap();
        assert!(run(&opts).is_err(), "{file}");
        assert!(!opts.out.exists());
    }
    for (file, word, bad) in [
        ("anchors.bin", 0, 64), // Ordered and in range, but on the wrong stride.
        ("anchors.bin", 0, 84),
        ("anchors.bin", 12, f32::NAN.to_bits()),
        ("anchors.bin", 12, 10f32.to_bits()),
        ("pairs.bin", 0, 2),
        ("pairs.bin", 1, 2),
        ("pairs.bin", 2, 0.2f32.to_bits()),
    ] {
        let opts = fixture(&dir);
        let mut data = fs::read(dir.join(file)).unwrap();
        data[4 * word..4 * word + 4].copy_from_slice(&bad.to_le_bytes());
        fs::write(dir.join(file), &data).unwrap();
        assert!(run(&opts).is_err(), "{file} word {word}");
        assert!(!opts.out.exists());
    }
    let mut opts = fixture(&dir);
    opts.out = dir.join("pairs.bin");
    let before = fs::read(&opts.out).unwrap();
    assert!(run(&opts).is_err());
    assert_eq!(fs::read(opts.out).unwrap(), before);
}

const SIDE: u32 = 128;
const BINS: usize = 8;
const CAT: Xyxy = Xyxy { x1: 8., y1: 8., x2: 48., y2: 48. };
const DOG: Xyxy = Xyxy { x1: 72., y1: 72., x2: 112., y2: 112. };

/// Raw head outputs for a cat and a dog, each with two boxes of its class. All boxes share the
/// object's left, top and right sides, so every IoU is a ratio of heights.
///
/// - Cat: the first box has IoU 29/40 = 0.725 with the cat. The second has 39/40, but overlaps the
///   first by 29/39 = 0.744: NMS removes it at 0.70 and keeps it at 0.78. That is below SEBF's 0.75,
///   so fusion never uses it. The first box also has a weak dog score, a second label.
/// - Dog: the first box has IoU 29.5/40 = 0.7375 with the dog. The second overlaps it by 0.855, so
///   NMS always removes it, and SEBF uses it to move the first box to an IoU above 0.75.
fn two_objects(iou_logit: Option<f32>) -> DetectorOutput {
    let anchors = make_anchors(SIDE, SIDE, &[8, 16, 32], 0.5);
    let a = anchors.len();
    let (mut boxes, mut classes) = (vec![0.; 4 * BINS * a], vec![-20.; 2 * a]);
    let logit = |p: f32| (p / (1. - p)).ln();
    for (id, object, height, [cat, dog]) in [
        (35, CAT, 29., [0.6, 0.05]),
        (51, CAT, 39., [0.3, 0.]),
        (171, DOG, 29.5, [0., 0.6]),
        (187, DOG, 34.5, [0., 0.55]),
    ] {
        let ([x, y], stride) = (anchors.point_px(id), anchors.strides[id]);
        let sides = [x - object.x1, y - object.y1, object.x2 - x, object.y1 + height - y];
        for (side, distance) in sides.into_iter().enumerate() {
            // Two neighboring bins, weighted so that their mean is the distance in strides.
            let (bin, part) = ((distance / stride) as usize, (distance / stride).fract());
            for (k, p) in (0..BINS).map(|k| (k, [1. - part, part].get(k.wrapping_sub(bin)).copied())) {
                boxes[(side * BINS + k) * a + id] = p.map_or(-16., |p| p.ln());
            }
        }
        for (class, p) in [cat, dog].into_iter().enumerate().filter(|&(_, p)| p > 0.) {
            classes[class * a + id] = logit(p);
        }
    }
    let head = HeadOutput {
        box_raw: Tensor::from_vec(boxes, [1, 4 * BINS, a]).unwrap(),
        cls_raw: Tensor::from_vec(classes, [1, 2, a]).unwrap(),
        mode: HeadMode::O2m,
        o2o: None,
        anchors,
        reg_max: BINS,
        num_classes: 2,
    };
    let iou_raw = iou_logit.map(|z| Tensor::from_vec(vec![z; a], [1, 1, a]).unwrap());
    DetectorOutput { head, iou_raw, aux_box_raw: Vec::new() }
}

/// Save `out` the way `candidate_dump` does, for one image as large as the canvas.
fn write_dump(dir: &Path, out: &DetectorOutput, iou_alpha: f32) {
    let (head, a) = (&out.head, out.head.num_anchors());
    let lb = Letterbox::compute(SIDE, SIDE, SIDE, SIDE, &Default::default());
    let (boxes, scores) = out.decode_images(iou_alpha).unwrap().remove(0);
    let logits = head.box_raw.to_vec::<f32>().unwrap();
    let iou = out.iou_raw.as_ref().map(|t| t.to_vec::<f32>().unwrap());
    let (mut anchors, mut pairs, mut kept) = (Vec::new(), Vec::new(), 0u32);
    for (j, (bbox, row)) in boxes.iter().zip(scores.as_chunks::<2>().0).enumerate() {
        let best = row[0].max(row[1]);
        if best <= 0.001 {
            continue;
        }
        let b = bbox.to_array();
        anchors.extend([j as u32, best.to_bits(), iou.as_ref().map_or(0, |z| z[j].to_bits()), 0]);
        anchors.extend(b.into_iter().chain(lb.unmap_xyxy(b)).map(f32::to_bits));
        anchors.extend((0..4 * BINS).map(|k| logits[k * a + j].to_bits()));
        for (class, &score) in row.iter().enumerate().filter(|&(_, &s)| s > 0.001) {
            pairs.extend([kept, class as u32, score.to_bits()]);
        }
        kept += 1;
    }
    let levels = head.anchors.levels.iter();
    let levels: Vec<_> = levels
        .map(|l| json!({"stride":l.stride, "height":l.height, "width":l.width, "start":l.start}))
        .collect();
    for (file, value) in [
        (
            "dump.json",
            json!({
                "imgsz":SIDE, "reg_max":BINS, "anchor_words":12 + 4 * BINS, "num_classes":2,
                "classes":["cat","dog"], "conf":0.001, "iou_alpha":iou_alpha, "has_iou_head":iou.is_some(),
                "dfl_margin":0, "input":false, "aug":null, "images":1, "anchor_records":kept,
                "pair_records":pairs.len() / 3, "levels":levels
            }),
        ),
        (
            "images.jsonl",
            json!({
                "index":0, "file":"sample.jpg", "orig":lb.orig, "ratio":lb.ratio, "pad":lb.pad,
                "anchor_start":0, "anchors":kept, "pair_start":0, "pairs":pairs.len() / 3
            }),
        ),
        (
            "split.json",
            json!({
                "images":[{"id":95,"file_name":"sample.jpg","width":SIDE,"height":SIDE}],
                "categories":[{"id":3,"name":"dog"},{"id":42,"name":"cat"}]
            }),
        ),
    ] {
        fs::write(dir.join(file), value.to_string()).unwrap();
    }
    for (file, words) in [("anchors.bin", anchors), ("pairs.bin", pairs)] {
        fs::write(dir.join(file), words.into_iter().flat_map(u32::to_le_bytes).collect::<Vec<_>>()).unwrap();
    }
}

fn options(dir: &Path, flags: &[&str]) -> Result<Options> {
    let [split, out] = ["split.json", "result.json"].map(|f| dir.join(f).to_str().unwrap().to_owned());
    let paths = ["--dump", dir.to_str().unwrap(), "--annotations", &split, "--out", &out];
    parse(paths.into_iter().chain(flags.iter().copied()).map(String::from))
}

fn results(opts: &Options) -> (Vec<u8>, Vec<Detection>) {
    let mut bytes = Vec::new();
    replay(opts, &mut bytes).unwrap();
    let rows: Vec<Value> = serde_json::from_slice(&bytes).unwrap();
    let number = |v: &Value| v.as_f64().unwrap();
    let dets = rows.iter().map(|row| {
        let [x, y, w, h] = std::array::from_fn(|i| number(&row["bbox"][i]));
        Detection {
            bbox: Xyxy::from_array([x, y, x + w, y + h].map(|v| v as f32)),
            score: number(&row["score"]) as f32,
            class: u32::from(row["category_id"] == 3),
        }
    });
    let dets = dets.collect();
    (bytes, dets)
}

const COMBINATIONS: [(f32, BoxFusion, ScoreRule); 8] = {
    use {BoxFusion as F, ScoreRule as S};
    [
        (0.70, F::None, S::None),
        (0.70, F::None, S::DflRank),
        (0.70, F::Sebf, S::None),
        (0.70, F::Sebf, S::DflRank),
        (0.78, F::None, S::None),
        (0.78, F::None, S::DflRank),
        (0.78, F::Sebf, S::None),
        (0.78, F::Sebf, S::DflRank),
    ]
};

#[test]
fn combinations_match_validation_and_count_the_objects_each_setting_recovers() {
    let dir = TestDir::new("replay-combinations");
    // Without an IoU head, with one that only ranking could read, and with one already in the scores.
    for (iou_logit, iou_alpha) in [(None, 0.), (Some(2.), 0.), (Some(2.), 0.5)] {
        let head = two_objects(iou_logit);
        write_dump(&dir, &head, iou_alpha);
        let mut seen = HashSet::new();
        for (iou, fusion, score) in COMBINATIONS {
            let text = iou.to_string();
            let flags = ["--iou", &text, "--fusion", fusion.as_str(), "--score", score.as_str()];
            let (bytes, got) = results(&options(&dir, &flags).unwrap());

            // The CPU postprocessing of `folo val`, from the raw head outputs. The image fills the canvas.
            let nms = NmsConfig { iou, fusion, score, ..NmsConfig::val() };
            let expected = head.detections(&nms, iou_alpha).unwrap().remove(0);
            assert_eq!(got.len(), expected.len(), "{flags:?}");
            for (g, e) in got.iter().zip(&expected) {
                assert_eq!((g.class, g.score.to_bits()), (e.class, e.score.to_bits()), "{flags:?}");
                for (g, e) in g.bbox.to_array().into_iter().zip(e.bbox.to_array()) {
                    assert!((g - e).abs() <= 1e-5, "{flags:?}: {g} vs {e}");
                }
            }

            // 0.78 keeps the better cat box and SEBF moves the dog box. Ranking recovers nothing.
            let (kept, fused) = (iou == 0.78, fusion == BoxFusion::Sebf);
            let found = [CAT, DOG].iter().zip(0..).map(|(truth, class)| {
                got.iter().any(|d| {
                    d.class == class && folo_vision::boxes::iou(&d.bbox, truth, IouKind::Iou) >= 0.75
                })
            });
            assert_eq!(found.collect::<Vec<_>>(), [kept, fused], "{flags:?}");
            assert_eq!(got.len(), 3 + usize::from(kept), "{flags:?}"); // One of them is the cat box's dog label.
            assert!(seen.insert(bytes), "{flags:?} repeats another combination");
        }
    }
}

#[test]
fn defaults_are_still_sebf_and_dfl_rank_at_078() {
    let dir = TestDir::new("replay-defaults");
    write_dump(&dir, &two_objects(None), 0.);
    let default = options(&dir, &[]).unwrap();
    let nms = NmsConfig { iou: 0.78, fusion: BoxFusion::Sebf, score: ScoreRule::DflRank, ..NmsConfig::val() };
    assert_eq!(default.nms, nms);
    let explicit = ["--iou", "0.78", "--fusion", "sebf", "--fusion-iou", "0.75", "--score", "dfl-rank"];
    assert_eq!(results(&default).0, results(&options(&dir, &explicit).unwrap()).0);
}

#[test]
fn refuses_settings_that_a_combination_would_ignore() {
    let dir = TestDir::new("replay-guards");
    let table = dir.join("rank.json");
    let zeros = |n: usize| vec![0.; n];
    let value = json!({
        "num_features":25, "center":zeros(25), "gain":vec![1.; 25], "bias":zeros(12), "output":zeros(12),
        "linear":zeros(25), "shift":0., "input":vec![zeros(12); 25]
    });
    fs::write(&table, value.to_string()).unwrap();
    let table = table.to_str().unwrap();
    for (flags, needs) in [
        (["--fusion-iou", "0.75", "--fusion", "none"], "--fusion sebf"),
        (["--iou-rank-blend", "0.2", "--score", "none"], "--score dfl-rank"),
        (["--rank-table", table, "--score", "none"], "--score dfl-rank"),
    ] {
        options(&dir, &flags[..2]).unwrap(); // Valid with the step on, which is the default.
        let error = options(&dir, &flags).err().unwrap().to_string();
        assert!(error.contains(needs), "{flags:?}: {error}");
    }
    for flags in [["--fusion", "w2"], ["--score", "dfl-loop"], ["--fusion", "--score"]] {
        assert!(options(&dir, &flags).is_err(), "{flags:?}");
    }
}

#[test]
fn every_combination_needs_a_complete_dump() {
    let dir = TestDir::new("replay-incomplete");
    let header = |field: &str, value: Value| {
        let path = dir.join("dump.json");
        let mut header: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        header[field] = value;
        fs::write(path, header.to_string()).unwrap();
    };
    let cases: [(&dyn Fn(), &str); 4] = [
        (&|| header("conf", json!(0.01)), "candidate floor"),
        (&|| header("anchor_words", json!(12)), "invalid candidate_dump header"), // No DFL logits.
        (&|| header("aug", json!(0)), "unaugmented"),
        (&|| fs::write(dir.join("anchors.bin"), []).unwrap(), "anchors.bin size"),
    ];
    for (damage, expected) in cases {
        write_dump(&dir, &two_objects(None), 0.);
        damage();
        for (_, fusion, score) in COMBINATIONS {
            let opts = options(&dir, &["--fusion", fusion.as_str(), "--score", score.as_str()]).unwrap();
            let error = replay(&opts, Vec::new()).unwrap_err().to_string();
            assert!(error.contains(expected), "{fusion:?} {score:?}: {error}");
        }
    }
}
