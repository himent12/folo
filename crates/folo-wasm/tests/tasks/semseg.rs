//! Semantic segmentation against `FoloSemSegModel::predict`, and pictures of masks against a plain reading of them.

use folo_nn::Module;
use folo_vision::semseg::{ClassMask, FoloSemSegModel, class_masks};
use folo_wasm::{ClassShare, PaintOptions, SemSegOptions, SemSegResult, SemSegmenter};

use super::common::{fill_named, perturb_named};
use super::*;

const STREET: [&str; 5] = ["road", "person", "dog", "sky", "tree"];

fn new_model(config: &ModelConfig, seed: u64) -> FoloSemSegModel {
    let mut m = FoloSemSegModel::new(config, &mut Rng::seed(seed)).unwrap();
    m.detector.set_classes(STREET.map(String::from).to_vec()).unwrap();
    randomize(&m, seed, m.detector.is_v2());
    perturb_named(&m, seed, 0.1, &["decoder.out.weight"]);
    // Equal mean scores, so that every class wins somewhere.
    m.eval();
    let _g = no_grad();
    let scores = m.forward(&Picture::new(90, 50).rect_input().0).unwrap().to_vec::<f32>().unwrap();
    let mean = |scores: &[f32]| scores.iter().sum::<f32>() / scores.len() as f32;
    let means = scores.chunks_exact(scores.len() / STREET.len()).map(mean).collect();
    let bias = &m.decoder.out.bias.as_ref().unwrap();
    bias.copy_from(&bias.sub(&Tensor::from_vec(means, [STREET.len()]).unwrap()).unwrap()).unwrap();
    m
}

fn semseg_file(config: &ModelConfig, seed: u64) -> Vec<u8> {
    let m = new_model(config, seed);
    save_to_bytes("wasm-semseg", "m.folo", |p| m.save(p).unwrap())
}

fn street_v1() -> ModelConfig {
    ModelConfig::new("n", STREET.len()).unwrap()
}

cached_bytes!(pub(crate) semseg_v1, semseg_file(&street_v1(), 21));
cached_bytes!(semseg_v2, semseg_file(&ModelConfig::new_v2("n", STREET.len()).unwrap(), 22));

pub(crate) fn semsegmenter(bytes: Vec<u8>, backend: BackendChoice) -> SemSegmenter {
    block_on(SemSegmenter::load(bytes, load_options(backend))).unwrap()
}

fn native(bytes: Vec<u8>) -> FoloSemSegModel {
    let file = FoloFile::from_bytes(bytes).unwrap();
    let mut m = FoloSemSegModel::from_file(&file, Purpose::Inference).unwrap();
    m.fuse().unwrap();
    m
}

fn try_predict(picture: &Picture, m: &SemSegmenter, json: &str) -> Result<SemSegResult, String> {
    block_on(m.predict(&picture.rgba, picture.w, picture.h, from_json(json)))
}

fn predict(picture: &Picture, m: &SemSegmenter, json: &str) -> SemSegResult {
    try_predict(picture, m, json).unwrap()
}

fn size(mask: &ClassMask) -> [usize; 2] {
    [mask.width(), mask.height()]
}

/// Part of the pixels at which two masks differ.
fn difference(a: &ClassMask, b: &ClassMask) -> f64 {
    assert_eq!(size(a), size(b));
    let differ = a.data().iter().zip(b.data()).filter(|(a, b)| a != b).count();
    differ as f64 / a.data().len() as f64
}

/// The summary counts the pixels of the mask, and leaves out no class and lists none that is not there.
fn assert_summary(result: &SemSegResult, what: &str) {
    let data = result.mask.data();
    let mut sum = 0.0;
    for ClassShare { class, name, pixels, fraction } in &result.classes {
        let count = data.iter().filter(|c| u32::from(**c) == *class).count();
        assert!(count > 0 && *pixels == count as u64, "{what}: {class} {pixels}, not {count}");
        assert_eq!((name.as_str(), *fraction), (STREET[*class as usize], count as f64 / data.len() as f64));
        sum += fraction;
    }
    assert!((sum - 1.0).abs() < 1e-9, "{what}: {sum}");
    let order: Vec<_> = result.classes.iter().map(|c| (std::cmp::Reverse(c.pixels), c.class)).collect();
    assert!(order.is_sorted(), "{what}: {order:?}");
}

#[test]
fn masks_are_those_of_native_prediction() {
    // Wide, tall, and already as large as the network's input.
    let pictures = [(90, 50), (57, 130), (96, 96)].map(|(w, h)| Picture::new(w, h));
    for (bytes, name) in [(semseg_v1(), "v1"), (semseg_v2(), "v2")] {
        let model = semsegmenter(bytes.clone(), BackendChoice::Cpu);
        let reference = native(bytes);
        for picture in &pictures {
            let what = format!("{name} {}x{}", picture.w, picture.h);
            let square = predict(picture, &model, r#"{"rect":false}"#);
            let want = reference.predict(std::slice::from_ref(&picture.rgb), IMGSZ).unwrap().remove(0);
            assert_eq!(size(&square.mask), [picture.w, picture.h].map(|v| v as usize), "{what}");
            assert!(square.mask == want, "{what}: {} differ", difference(&square.mask, &want));
            assert!(square.classes.len() > 2, "{what}: needs classes, {:?}", square.classes);
            assert_summary(&square, &what);

            let _g = no_grad();
            let (input, lb) = picture.rect_input();
            let want = class_masks(&reference.forward(&input).unwrap(), &[lb]).unwrap().remove(0);
            let rect = predict(picture, &model, "{}");
            assert!(rect.mask == want, "{what} rect: {} differ", difference(&rect.mask, &want));
            assert_eq!(rect.mask == square.mask, picture.w == picture.h, "{what}: `rect` is idle");
            assert_summary(&rect, &what);
        }
    }
}

#[test]
fn a_coarser_mask_has_the_classes_at_the_centres_of_its_cells() {
    let model = semsegmenter(semseg_v1(), BackendChoice::Cpu);
    let picture = Picture::new(288, 144);
    assert_eq!(predict(&picture, &model, r#"{"maskSize":288}"#).mask, predict(&picture, &model, "{}").mask);
    for rect in [true, false] {
        let run = |size: u32| predict(&picture, &model, &format!(r#"{{"rect":{rect},"maskSize":{size}}}"#));
        let (full, coarse) = (run(288), run(96));
        assert_eq!([size(&full.mask), size(&coarse.mask)], [[288, 144], [96, 48]]);
        assert_eq!((coarse.image.width, coarse.image.height), (288, 144));
        let centres = (0..48).flat_map(|y| (0..96).map(move |x| (3 * x + 1, 3 * y + 1)));
        let centres = centres.map(|(x, y)| full.mask.get(x, y)).collect();
        // A pixel on the border of two classes can fall to either.
        assert!(difference(&coarse.mask, &ClassMask::from_raw(96, 48, centres).unwrap()) < 1e-3);
        assert_summary(&coarse, "coarse");
        for class in &full.classes {
            let same = coarse.classes.iter().find(|c| c.class == class.class).map_or(0.0, |c| c.fraction);
            assert!((same - class.fraction).abs() < 0.01, "{class:?}: {same}");
        }
    }

    let strip = Picture::new(2100, 4);
    assert_eq!(size(&predict(&strip, &model, "{}").mask), [2048, 4]);
    for bad in [31, 8193] {
        let error = try_predict(&picture, &model, &format!(r#"{{"maskSize":{bad}}}"#)).unwrap_err();
        assert_eq!(error, format!("mask_size must be in 32..=8192, got {bad}"));
    }
    for (w, h) in [(288, 143), (0, 144), (u32::MAX, u32::MAX)] {
        assert!(block_on(model.predict(&picture.rgba, w, h, SemSegOptions::default())).is_err());
    }
}

/// Channels of `#rrggbb`.
fn channels(css: &str) -> [f32; 3] {
    [1, 3, 5].map(|at| f32::from(u8::from_str_radix(&css[at..at + 2], 16).unwrap()))
}

#[test]
fn pictures_of_masks_have_the_colours_of_the_classes() {
    let model = semsegmenter(semseg_v1(), BackendChoice::Cpu);
    let own = ["#000000", "#ff0000", "#00FF00", "#0000ff", "#fefefe"];
    let default = model.info().colors.clone().unwrap();
    assert_eq!(default.len(), STREET.len());
    // Every class, a value above them all, and the value of unlabelled pixels.
    let mask = ClassMask::from_raw(4, 2, vec![0, 1, 2, 3, 4, 5, 255, 1]).unwrap();
    // As large as the mask, larger by no whole number, and smaller.
    let pictures = [(4, 2), (11, 7), (3, 1)].map(|(w, h)| Picture::new(w, h));
    let all: &[usize] = &[0, 1, 2, 3, 4];
    let own_json = format!(r#""colors":{own:?}"#);
    let mut seen = Vec::new();
    for (json, opacity, colors, painted) in [
        ("{}".into(), 0.5, &default[..], all),
        (r#"{"opacity":0.8}"#.into(), 0.8, &default, all),
        (r#"{"opacity":1}"#.into(), 1.0, &default, all),
        (r#"{"opacity":0}"#.into(), 0.0, &default, all),
        (format!("{{{own_json}}}"), 0.5, &own.map(String::from), all),
        (r#"{"classes":["Person",3]}"#.into(), 0.5, &default, &[1, 3]),
        (r#"{"classes":[]}"#.into(), 0.5, &default, &[]),
        (r#"{"opacity":null,"colors":null,"classes":null,"unknown":1}"#.into(), 0.5, &default, all),
    ] {
        let opts: PaintOptions = from_json(&json);
        let color =
            |class: u8| painted.contains(&usize::from(class)).then(|| channels(&colors[usize::from(class)]));
        let layer = model.colorize(&mask, &opts).unwrap();
        assert_eq!(layer.len(), 4 * 8);
        for (pixel, &class) in layer.as_chunks::<4>().0.iter().zip(mask.data()) {
            let want = color(class).map_or([0.0; 4], |[r, g, b]| [r, g, b, (opacity * 255.0f32).round()]);
            assert_eq!(pixel.map(f32::from), want, "{json} {class}");
        }
        for picture in &pictures {
            let mut rgba = picture.rgba.clone();
            model.overlay(&mask, &mut rgba, picture.w, picture.h, &opts).unwrap();
            let mut pixels = rgba.as_chunks::<4>().0.iter().zip(picture.rgba.as_chunks::<4>().0);
            for y in 0..picture.h {
                for x in 0..picture.w {
                    let (got, before) = pixels.next().unwrap();
                    let cell = |v: u32, n: u32, cells: f32| ((v as f32 + 0.5) * cells / n as f32) as usize;
                    let class = mask.get(cell(x, picture.w, 4.0), cell(y, picture.h, 2.0));
                    let [r, g, b, alpha] = before.map(f32::from);
                    let want = color(class).map_or([r, g, b], |c| {
                        [(r, c[0]), (g, c[1]), (b, c[2])].map(|(v, c)| v + (c - v) * opacity)
                    });
                    let near = got.iter().zip(want).all(|(g, w)| (f32::from(*g) - w).abs() <= 1.0);
                    assert!(near && f32::from(got[3]) == alpha, "{json} {x} {y}: {got:?}, not {want:?}");
                    assert!(color(class).is_some() || got == before, "{json} {x} {y}");
                }
            }
        }
        seen.push(layer);
    }
    assert_eq!(seen[0], seen[7]);
    seen.pop();
    let distinct: std::collections::BTreeSet<_> = seen.iter().collect();
    assert_eq!(distinct.len(), seen.len(), "an option is idle");

    let picture = &pictures[0];
    let overlay = |mask: &ClassMask, json: &str, h: u32| {
        model.overlay(mask, &mut picture.rgba.clone(), picture.w, h, &from_json(json)).unwrap_err()
    };
    for (json, message) in [
        (r#"{"opacity":1.5}"#, "opacity must be in 0..=1, got 1.5"),
        (r##"{"colors":["#ffffff"]}"##, "colors: expected one for each of 5 classes, got 1"),
        (r#"{"colors":["red"]}"#, "colors: expected \"#rrggbb\", got \"red\""),
        (r#"{"classes":["car"]}"#, "classes: the model has no class named \"car\""),
        (r#"{"classes":[5]}"#, "classes: the model has no class 5, its ids are below 5"),
    ] {
        assert_eq!(model.colorize(&mask, &from_json(json)).unwrap_err(), message);
        assert_eq!(overlay(&mask, json, 2), message);
    }
    assert!(overlay(&mask, "{}", 3).contains("RGBA bytes for a 4x3 image"));
    assert_eq!(overlay(&ClassMask::new(0, 3, 0), "{}", 2), "the mask is empty (0x3)");
    assert_json_err_all::<PaintOptions>(&[
        r#"{"opacity":"half"}"#,
        r#"{"colors":[1]}"#,
        r#"{"classes":[1.5]}"#,
    ]);
}

#[test]
fn json_of_results_and_of_the_model() {
    let model = semsegmenter(semseg_v1(), BackendChoice::Cpu);
    let found = predict(&Picture::new(40, 30), &model, r#"{"rect":null,"maskSize":null,"unknown":1}"#);
    let keys = ["backend", "classes", "device", "image", "mask", "model_id", "timing"];
    assert_eq!(sorted_json_keys(&found), keys);
    // JS adds the values as a `Uint8Array`.
    assert_eq!(
        serde_json::to_value(&found).unwrap()["mask"],
        serde_json::json!({ "width": 40, "height": 30 })
    );
    assert_eq!(sorted_json_keys(&found.classes[0]), ["class", "fraction", "name", "pixels"]);
    assert_eq!((found.model_id.as_str(), found.backend, found.image.width), ("m_1", Backend::Cpu, 40));

    let info = model.info();
    assert_eq!((info.task.as_str(), info.arch.as_str(), info.imgsz), ("semseg", "folo-n", IMGSZ));
    assert_eq!(info.classes, STREET);
    let json = serde_json::to_value(info).unwrap();
    assert_eq!(json["colors"], serde_json::json!(["#4cc9f0", "#f72585", "#ffb703", "#80ed99", "#9d7cff"]));
    assert!(json.get("numProtos").is_none() && json.get("kptShape").is_none());
    assert_json_err_all::<SemSegOptions>(&[r#"{"rect":1}"#, r#"{"maskSize":-1}"#, r#"{"maskSize":99.5}"#]);
}

#[test]
fn scores_that_are_no_numbers_are_an_error() {
    let m = new_model(&street_v1(), 23);
    for bad in [f32::INFINITY, f32::NAN] {
        assert_eq!(fill_named(&m, bad, |name| name == "decoder.out.bias"), 1);
        let bytes = save_to_bytes("wasm-semseg", "bad.folo", |p| m.save(p).unwrap());
        let error =
            try_predict(&Picture::new(40, 30), &semsegmenter(bytes, BackendChoice::Cpu), "{}").unwrap_err();
        assert_eq!(error, "the network's scores are not finite numbers", "{bad}");
    }
}

#[test]
fn webgpu_gives_the_masks_of_the_cpu() {
    if !has_gpu() {
        return;
    }
    let picture = Picture::new(130, 100);
    for (bytes, precision, tolerance) in [
        (semseg_v1(), Precision::F32, 1e-3),
        (semseg_v2(), Precision::F32, 1e-3),
        (semseg_v2(), Precision::F16, 0.02),
    ] {
        let want = predict(&picture, &semsegmenter(bytes.clone(), BackendChoice::Cpu), "{}");
        assert!(want.classes.len() > 2, "needs classes, {:?}", want.classes);
        let load = LoadOptions { precision: Some(precision), ..load_options(BackendChoice::Webgpu) };
        let model = block_on(SemSegmenter::load(bytes, load)).unwrap();
        assert_eq!(model.info().precision == precision, model.info().precision_fallback.is_none());
        let got = predict(&picture, &model, "{}");
        assert_eq!(got.backend, Backend::Webgpu);
        let differ = difference(&got.mask, &want.mask);
        assert!(differ < tolerance, "{precision:?}: {differ} of the pixels differ");
        assert_summary(&got, "WebGPU");
    }
}
