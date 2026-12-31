//! Image classification against `FoloClassifier::predict`.

use folo_vision::classify::{ClassifyHeadConfig, FoloClassifier};
use folo_wasm::{ClassScore, Classifier, ClassifyResult};

use super::common::perturb_named;
use super::*;

const FLOWERS: [&str; 7] = ["aster", "daisy", "iris", "lily", "rose", "tulip", "violet"];

fn classify_file(config: ModelConfig, seed: u64) -> Vec<u8> {
    let head = ClassifyHeadConfig { embed: 64, dropout: 0.2 };
    let mut m = FoloClassifier::with_rng(&config, head, &mut Rng::seed(seed)).unwrap();
    m.set_classes(FLOWERS.map(String::from).to_vec()).unwrap();
    randomize(&m, seed, config.family == "folo2");
    // Probabilities that differ: those of a new model are nearly equal.
    perturb_named(&m, seed, 0.02, &["head.linear.weight"]);
    save_to_bytes("wasm-classify", "m.folo", |p| m.save(p).unwrap())
}

cached_bytes!(pub(crate) classify_v1, classify_file(ModelConfig::new("n", FLOWERS.len()).unwrap(), 12));
cached_bytes!(classify_v2, classify_file(ModelConfig::new_v2("n", FLOWERS.len()).unwrap(), 13));

pub(crate) fn classifier(bytes: Vec<u8>, backend: BackendChoice) -> Classifier {
    block_on(Classifier::load(bytes, load_options(backend))).unwrap()
}

fn classify(picture: &Picture, m: &Classifier, json: &str) -> ClassifyResult {
    block_on(m.predict(&picture.rgba, picture.w, picture.h, from_json(json))).unwrap()
}

#[test]
fn classes_are_those_of_native_prediction() {
    // Wide, tall and square, larger and smaller than the network's input.
    let pictures = [(250, 131), (57, 90), (96, 96), (192, 192), (3, 40)].map(|(w, h)| Picture::new(w, h));
    for bytes in [classify_v1(), classify_v2()] {
        let model = classifier(bytes.clone(), BackendChoice::Cpu);
        let mut reference =
            FoloClassifier::from_file(&FoloFile::from_bytes(bytes).unwrap(), Purpose::Inference).unwrap();
        reference.fuse().unwrap();
        reference.set_imgsz(IMGSZ);
        for picture in &pictures {
            let what = format!("{} {}x{}", model.info().family, picture.w, picture.h);
            let want = reference.predict(&picture.rgb).unwrap();
            assert!((0.2..0.99).contains(&want.top1_prob()), "{what}: needs a winner, {:?}", want.probs);
            let all = classify(picture, &model, r#"{"topK":1000}"#).top;
            assert_eq!(all.len(), FLOWERS.len(), "{what}");
            for ClassScore { class, name, score } in &all {
                assert_eq!(name, FLOWERS[*class as usize], "{what}");
                // The native method divides pixels by 255 where the browser multiplies by 1/255.
                assert!(
                    (score - want.probs[*class as usize]).abs() < 1e-5,
                    "{what}: {name} {score}, {:?}",
                    want.probs
                );
            }
            assert_eq!(classify(picture, &model, "{}").top, all[..5], "{what}");
            assert_eq!(classify(picture, &model, r#"{"topK":2}"#).top, all[..2], "{what}");
            assert_eq!(all[..5].iter().map(|c| c.class).collect::<Vec<_>>(), want.top5, "{what}");
        }
        let picture = &pictures[0];
        let zero = block_on(model.predict(&picture.rgba, 250, 131, from_json(r#"{"topK":0}"#)));
        assert_eq!(zero.unwrap_err(), "top_k must be at least 1");
        assert!(block_on(model.predict(&picture.rgba, 250, 130, from_json("{}"))).is_err());
    }
}

#[test]
fn webgpu_gives_the_probabilities_of_the_cpu() {
    if !has_gpu() {
        return;
    }
    let picture = Picture::new(130, 100);
    for (bytes, precision, tolerance) in [
        (classify_v1(), Precision::F32, 1e-3),
        (classify_v2(), Precision::F32, 1e-3),
        (classify_v2(), Precision::F16, 0.05),
    ] {
        let want = classify(&picture, &classifier(bytes.clone(), BackendChoice::Cpu), r#"{"topK":7}"#);
        let load = LoadOptions { precision: Some(precision), ..load_options(BackendChoice::Webgpu) };
        let model = block_on(Classifier::load(bytes, load)).unwrap();
        assert_eq!(model.info().precision == precision, model.info().precision_fallback.is_none());
        let got = classify(&picture, &model, r#"{"topK":7}"#);
        assert_eq!((got.backend, got.top.len()), (Backend::Webgpu, want.top.len()));
        for w in &want.top {
            let g = got.top.iter().find(|g| g.class == w.class).unwrap();
            assert!((g.score - w.score).abs() < tolerance, "{precision:?}: {g:?}, {w:?}");
        }
    }
}
