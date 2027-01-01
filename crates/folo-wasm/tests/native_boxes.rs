//! The boxes that `native_boxes.mjs` expects from the built browser module, checked on the native build.
//!
//! The other tests of this crate compile both sides for one machine. This pair runs one model on two: here natively, there
//! with the module's own kernels. Both make the model and the image from the same formulas, so no weights are stored. When
//! a change of the model is intended, `FOLO_BLESS=1 cargo test -p folo-wasm --test native_boxes` records the boxes again.

mod common;

use std::path::Path;

use common::{assert_boxes_close_unordered, block_on, from_json, save_to_bytes};
use folo_api::ScoredBox;
use folo_core::{Tensor, no_grad, rng::Rng};
use folo_nn::Module;
use folo_vision::{FoloModel, ModelConfig};
use folo_wasm::Detector;

const WIDTH: u32 = 200;
const HEIGHT: u32 = 120;

/// `native_boxes.json`. The numbers of the model are chosen so that its signal neither fades nor explodes and every level
/// finds a few boxes.
#[derive(serde::Deserialize)]
struct Recorded {
    /// `running_var` of every batch norm, in the order of the model's tensors.
    variances: Vec<f32>,
    /// Range of the weights of the box outputs, and for each level that of the class outputs and their bias.
    box_gain: f64,
    class_gains: [f64; 3],
    class_biases: [f32; 3],
    /// The boxes on a canvas of 256x160, and of 256x256 with `rect` off.
    trimmed: Vec<ScoredBox>,
    square: Vec<ScoredBox>,
}

fn json(value: &impl serde::Serialize) -> String {
    serde_json::to_string(value).unwrap()
}

impl Recorded {
    fn to_json(&self) -> String {
        let boxes =
            |b: &[ScoredBox]| b.iter().map(|b| format!("    {}", json(b))).collect::<Vec<_>>().join(",\n");
        format!(
            "{{\n  \"variances\": {},\n  \"box_gain\": {},\n  \"class_gains\": {},\n  \"class_biases\": {},\n  \
             \"trimmed\": [\n{}\n  ],\n  \"square\": [\n{}\n  ]\n}}\n",
            json(&self.variances),
            json(&self.box_gain),
            json(&self.class_gains),
            json(&self.class_biases),
            boxes(&self.trimmed),
            boxes(&self.square),
        )
    }
}

/// A function from an index to a number from 0 to below 1, which depends on `name` and the index alone.
fn noise(name: &str) -> impl Fn(usize) -> f64 {
    let hash = name.bytes().fold(2_166_136_261_u32, |h, b| (h ^ u32::from(b)).wrapping_mul(16_777_619));
    move |i| {
        let mut x = hash.wrapping_add((i as u32).wrapping_mul(2_654_435_769));
        x = (x ^ (x >> 16)).wrapping_mul(0x85EB_CA6B);
        x = (x ^ (x >> 13)).wrapping_mul(0xC2B2_AE35);
        f64::from(x ^ (x >> 16)) / 4_294_967_296.0
    }
}

/// The `n` values of tensor `name`. `variances` gives one value per batch norm.
fn values(name: &str, dims: &[usize], variances: &mut impl Iterator<Item = f32>, r: &Recorded) -> Vec<f32> {
    let n = dims.iter().product();
    let level = (0..3).find(|l| name.contains(&format!(".p{}.out.", l + 3)));
    let class = name.starts_with("head.cls.");
    match (name.rsplit('.').next().unwrap(), level) {
        ("running_var", _) => vec![variances.next().expect("one variance per batch norm"); n],
        ("weight", _) if dims.len() == 4 => {
            let gain = level.map_or(1.0, |l| if class { r.class_gains[l] } else { r.box_gain });
            let limit = gain / (dims[1..].iter().product::<usize>() as f64).sqrt();
            let random = noise(name);
            (0..n).map(|i| (limit * (2.0 * random(i) - 1.0)) as f32).collect()
        }
        ("weight", _) => vec![1.0; n],
        // Each level finds only its own third of the classes, so the class of a box tells its level.
        ("bias", Some(l)) if class => {
            (0..n).map(|i| if i % 3 == l { r.class_biases[l] } else { -60.0 }).collect()
        }
        // Short distances are likelier, so that few boxes end at the edge of the image.
        ("bias", Some(_)) => (0..n).map(|i| -0.25 * (i % 16) as f32).collect(),
        _ => vec![0.0; n],
    }
}

fn model(r: &Recorded) -> Vec<u8> {
    // The layout of the published folo-n.
    let config = ModelConfig { compact_box: true, ..ModelConfig::new("n", 80).unwrap() };
    let mut m = FoloModel::with_rng(config, &mut Rng::seed(0)).unwrap();
    m.set_classes((0..80).map(|i| format!("c{i}")).collect()).unwrap();
    m.set_imgsz(256);
    let _guard = no_grad();
    let mut variances = r.variances.iter().copied();
    for t in m.named_tensors() {
        let dims = t.tensor.dims();
        let data = values(&t.name, dims, &mut variances, r);
        t.tensor.copy_from(&Tensor::from_vec(data, dims).unwrap()).unwrap();
    }
    assert!(variances.next().is_none(), "one variance per batch norm");
    save_to_bytes("wasm-native-boxes", "m.folo", |p| m.save(p).unwrap())
}

/// RGBA, in blocks of 8x8 pixels of one colour each.
fn image() -> Vec<u8> {
    let random = noise("picture 325");
    (0..WIDTH * HEIGHT)
        .flat_map(|i| {
            let (x, y) = (i % WIDTH, i / WIDTH);
            let block = (y / 8 * (WIDTH / 8) + x / 8) as usize;
            let [r, g, b] = [0, 1, 2].map(|c| (random(block * 3 + c) * 256.0) as u8);
            [r, g, b, 255]
        })
        .collect()
}

#[test]
fn recorded_boxes_are_those_of_the_native_build() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/native_boxes.json");
    let mut recorded: Recorded = from_json(&std::fs::read_to_string(&path).unwrap());
    let bless = std::env::var_os("FOLO_BLESS").is_some();
    let detector = block_on(Detector::load(model(&recorded), from_json(r#"{"backend":"cpu"}"#))).unwrap();
    let image = image();
    for (name, rect, want) in
        [("trimmed", true, &mut recorded.trimmed), ("square", false, &mut recorded.square)]
    {
        let find = |more: &str| {
            let opts = from_json(&format!(r#"{{"preset":"fast","rect":{rect}{more}}}"#));
            block_on(detector.detect(&image, WIDTH, HEIGHT, opts)).unwrap().response.boxes
        };
        let got = find("");
        assert!(got.is_sorted_by(|a, b| a.score >= b.score), "{name}: the highest score comes first");
        for b in &got {
            assert_eq!(b.name, format!("c{}", b.class), "{name}: {b:?}");
        }

        // Another machine rounds differently. These are the likeliest ways for that to decide which boxes are found. Two
        // classes with nearly the same score in one place are not looked for.
        for limits in [r#","conf":0.249,"iou":0.71"#, r#","conf":0.251,"iou":0.69"#] {
            assert_eq!(find(limits), got, "{name}: a score or an overlap is close to its limit");
        }
        let all = find(r#","iou":1.0"#);
        for (i, a) in all.iter().enumerate() {
            let tie = all[..i].iter().find(|b| b.class == a.class && (b.score - a.score).abs() < 0.001);
            assert!(tie.is_none(), "{name}: NMS could keep either of {a:?} and {tie:?}");
        }
        assert!(all.len() > got.len(), "{name}: NMS removes nothing");
        for level in 0..3 {
            assert!(got.iter().any(|b| b.class % 3 == level), "{name}: level {level} finds nothing");
        }

        if bless {
            *want = got;
        } else {
            assert_boxes_close_unordered(&got, want, 1e-4, 0.05, true, name);
        }
    }
    if bless {
        std::fs::write(&path, recorded.to_json()).unwrap();
    }
}
