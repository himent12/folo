//! [`FoloClassifier`]: forward, files, fusing and transfer.

use folo_core::rng::Rng;
use folo_core::{Tensor, no_grad};
use folo_nn::Module;
use folo_nn::io::{FloatDType, FoloFile, ModelFile, Purpose};
use folo_test_support::TestDir;
use rayon::prelude::*;

use crate::Detector;
use crate::classify::*;
use crate::model::ModelConfig;
use crate::obb::FoloObbModel;
use crate::test_util::{
    assert_all_params_finite_nonzero, assert_slice_close, assert_tensors_close, f32v, max_abs_diff, test_gpu,
};

fn config(v2: bool) -> ModelConfig {
    if v2 { ModelConfig::new_v2("n", 6) } else { ModelConfig::new("n", 6) }.unwrap()
}

fn images(n: usize) -> Tensor {
    Tensor::rand_uniform([n, 3, 64, 64], 0.0, 1.0, &mut Rng::seed(9))
}

fn small_head(dropout: f32) -> ClassifyHeadConfig {
    ClassifyHeadConfig { embed: 64, dropout }
}

fn param(m: &dyn Module, name: &str) -> Vec<f32> {
    f32v(&m.named_tensors().into_iter().find(|t| t.name == name).expect(name).tensor)
}

#[test]
fn every_parameter_learns_from_one_step() {
    for v2 in [false, true] {
        let m = FoloClassifier::new(&config(v2)).unwrap();
        assert_eq!(m.arch(), if v2 { "folo2-n-classify" } else { "folo-n-classify" });
        assert_eq!(m.head_config(), ClassifyHeadConfig { embed: 1280, dropout: 0.0 });
        let logits = m.forward(&images(2)).unwrap();
        assert_eq!(logits.dims(), [2, 6]);
        let loss = classification_loss(&logits, &[4, 1], 0.1).unwrap();
        assert_all_params_finite_nonzero(&m, &loss.backward().unwrap(), 0.0);
        assert!(m.forward(&Tensor::zeros([1, 3, 64, 40])).is_err());
        assert!(m.forward(&Tensor::zeros([1, 1, 64, 64])).is_err());
    }
}

#[test]
fn every_scale_and_family_builds() {
    ["s", "m", "l", "x"].into_par_iter().flat_map_iter(|s| [(s, false), (s, true)]).for_each(
        |(scale, v2)| {
            let c = if v2 { ModelConfig::new_v2(scale, 6) } else { ModelConfig::new(scale, 6) }.unwrap();
            // The names and shapes of the detector's backbone, without its neck and head.
            let m = FoloClassifier::with_rng(&c, small_head(0.0), &mut Rng::seed(0)).unwrap();
            let d = Detector::from_model_config(&c, &mut Rng::seed(0)).unwrap();
            let backbone = |m: &dyn Module| -> Vec<(String, Vec<usize>)> {
                let named = m.named_tensors().into_iter().filter(|t| t.name.starts_with("backbone."));
                named.map(|t| (t.name, t.tensor.dims().to_vec())).collect()
            };
            assert_eq!(backbone(&m), backbone(&d), "{}", m.arch());
        },
    );
}

#[test]
fn files_keep_the_model_and_its_task() {
    let dir = TestDir::new("classify-files");
    for v2 in [false, true] {
        let mut m = FoloClassifier::with_rng(&config(v2), small_head(0.2), &mut Rng::seed(4)).unwrap();
        m.set_classes(["ant", "bee", "cat", "dog", "elk", "fox"].map(String::from).to_vec()).unwrap();
        m.set_imgsz(64);
        m.eval();
        let _g = no_grad();
        let (x, path) = (images(2), dir.join(format!("m{v2}.folo")));
        let want = m.forward(&x).unwrap();
        m.save(&path).unwrap();

        let file = FoloFile::open(&path).unwrap();
        assert_eq!(file.task().as_str(), "classify");
        // The keys every task file has.
        let meta = file.as_custom_metadata().unwrap();
        let config: serde_json::Value = meta.parse_config().unwrap();
        let base = if v2 { "folo2-n" } else { "folo-n" };
        assert_eq!((meta.arch.as_str(), &config["arch"]), (m.arch().as_str(), &base.into()));
        assert_eq!((&config["family"], &config["spec"]), (&"folo-classify".into(), &1.into()));
        assert_eq!((&config["classes"][5], &config["imgsz"]), (&"fox".into(), &64.into()));
        assert_eq!(config["detector"], serde_json::to_value(m.config()).unwrap());
        assert!(ModelFile::open(&path).is_err(), "a detection loader must refuse it");
        assert!(FoloObbModel::from_file(&file, Purpose::Inference).is_err());
        let back = FoloClassifier::open(&path).unwrap();
        assert_eq!((back.classes(), back.imgsz(), back.arch()), (m.classes(), 64, m.arch()));
        assert_eq!(back.head_config(), small_head(0.2));
        assert_eq!(f32v(&back.forward(&x).unwrap()), f32v(&want));

        // A fused half-precision export loads for inference only.
        let small = dir.join(format!("half{v2}.folo"));
        m.export(&small, FloatDType::F16).unwrap();
        let fused = FoloFile::open(&small).unwrap();
        assert!(FoloClassifier::from_file(&fused, Purpose::Training).is_err());
        let fused = FoloClassifier::from_file(&fused, Purpose::Inference).unwrap();
        assert!(fused.is_fused());
        assert_tensors_close(&fused.forward(&x).unwrap(), &want, 0.02, "half precision");

        m.fuse().unwrap();
        m.fuse().unwrap();
        assert!(m.named_tensors().iter().all(|t| !t.name.contains(".bn.")));
        assert_tensors_close(&m.forward(&x).unwrap(), &want, 1e-3, "fused");
    }
}

#[test]
fn weights_transfer_from_detectors_and_classifiers() {
    let dir = TestDir::new("classify-transfer");
    let source = Detector::from_model_config(&config(false), &mut Rng::seed(77)).unwrap();
    let path = dir.join("detect.folo");
    source.as_v1().unwrap().save(&path).unwrap();
    let file = FoloFile::open(&path).unwrap();
    let (stem, conv, linear) =
        ("backbone.psa.cv1.conv.weight", "head.conv.conv.weight", "head.linear.weight");

    let build =
        |seed| FoloClassifier::with_rng(&config(false), small_head(0.0), &mut Rng::seed(seed)).unwrap();
    let m = build(1);
    let own = param(&m, conv);
    let report = m.transfer_from(&file).unwrap();
    assert!(report.loaded.iter().all(|n| n.starts_with("backbone.")));
    assert_eq!(param(&m, stem), param(&source, stem));
    assert_eq!(param(&m, conv), own);
    // Another family has other tensors.
    assert!(FoloClassifier::new(&config(true)).unwrap().transfer_from(&file).is_err());

    // From a classifier the head comes along, and the last layer only for the same classes.
    let path = dir.join("classify.folo");
    m.save(&path).unwrap();
    let file = FoloFile::open(&path).unwrap();
    let (same, mut other) = (build(2), build(2));
    other.set_classes((0..6).map(|c| format!("other{c}")).collect()).unwrap();
    let fresh = param(&other, linear);
    same.transfer_from(&file).unwrap();
    other.transfer_from(&file).unwrap();
    assert_eq!((param(&same, conv), param(&other, conv)), (own.clone(), own));
    assert_eq!((param(&same, linear), param(&other, linear)), (param(&m, linear), fresh));
}

#[test]
fn dropout_is_seeded_and_only_for_training() {
    let mut m = FoloClassifier::with_rng(&config(false), small_head(0.5), &mut Rng::seed(3)).unwrap();
    let _g = no_grad();
    // Constant features, so the logits show the mask alone.
    let features = Tensor::ones([2, 64]);
    let run = |m: &FoloClassifier| f32v(&m.dropout(features.clone()).unwrap());
    let first = run(&m);
    let kept = first.iter().filter(|&&v| v == 2.0).count();
    assert!(first.iter().all(|&v| v == 0.0 || v == 2.0) && (40..=88).contains(&kept), "{kept}");
    assert_ne!(run(&m), first);
    m.seed_dropout(0);
    assert_eq!(run(&m), first);
    m.eval();
    assert_eq!(run(&m), vec![1.0; 128]);
    m.train();
    m.set_dropout(0.0).unwrap();
    assert_eq!(run(&m), vec![1.0; 128]);
    assert!(m.set_dropout(1.0).is_err() && m.set_dropout(f32::NAN).is_err());
}

#[test]
fn predictions_are_probabilities_with_names() {
    let mut m = FoloClassifier::with_rng(&config(false), small_head(0.0), &mut Rng::seed(3)).unwrap();
    assert!(m.set_classes(vec!["one".into()]).is_err());
    m.set_imgsz(64);
    m.fuse().unwrap();
    let r = m.predict(&folo_data::Image::new(90, 40, [120, 60, 30])).unwrap();
    assert!((r.probs.iter().sum::<f32>() - 1.0).abs() < 1e-5);
    assert_eq!((r.top5.len(), r.top5[0], r.top1_name()), (5, r.top1, m.classes()[r.top1 as usize].as_str()));
    let logits = f32v(&m.forward(&images(2)).unwrap());
    for (r, row) in m.classify(&images(2)).unwrap().iter().zip(logits.chunks(6)) {
        assert!((0..6).all(|c| row[r.top1 as usize] >= row[c]));
    }
    let bad = ClassifyHeadConfig { embed: 0, dropout: 0.0 };
    assert!(FoloClassifier::with_rng(&config(false), bad, &mut Rng::seed(0)).is_err());
}

#[test]
fn gpu_outputs_and_gradients_match_the_cpu() {
    let Some(gpu) = test_gpu() else { return };
    let mut m = FoloClassifier::with_rng(&config(false), small_head(0.0), &mut Rng::seed(3)).unwrap();
    let step = |m: &FoloClassifier, x: &Tensor| {
        let logits = m.forward(x).unwrap();
        let g = classification_loss(&logits, &[2, 5], 0.1).unwrap().backward().unwrap();
        (f32v(&logits), f32v(g.get(&m.head.linear.weight).unwrap()))
    };
    let (want, want_grad) = step(&m, &images(2));
    m.to_device(gpu).unwrap();
    assert_eq!(m.device(), gpu);
    let (got, grad) = step(&m, &images(2).to_device(gpu).unwrap());
    assert!(max_abs_diff(&got, &want) < 1e-2, "{got:?} {want:?}");
    let scale = want_grad.iter().fold(0.0f32, |s, v| s.max(v.abs()));
    assert_slice_close(&grad, &want_grad, 0.05 * scale, "gradient");
}
