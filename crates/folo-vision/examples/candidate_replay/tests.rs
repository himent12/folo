use super::*;
use folo_test_support::TestDir;
use folo_vision::decode::{decode_boxes, dfl_entropy, make_anchors, side_precisions};
use folo_vision::edges::refine_image_boxes;
use folo_vision::nms::non_max_suppression_with_inputs;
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
