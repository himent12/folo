//! Opening a task file for inference: the detector starts as zeros, and none of them stay in the model.

use std::path::Path;

use folo_core::rng::Rng;
use folo_core::{Tensor, no_grad};
use folo_data::dataset::pose::KeypointLayout;
use folo_nn::io::{FoloFile, ModelConfig, Purpose};
use folo_nn::{Module, init};
use folo_test_support::TestDir;

use super::tests::{configs, random_images, randomize};
use crate::classify::{ClassifyHeadConfig, FoloClassifier};
use crate::depth::{DepthRange, FoloDepthModel};
use crate::export::onnx::OnnxOptions;
use crate::model::Detector;
use crate::obb::FoloObbModel;
use crate::pose::FoloPoseModel;
use crate::segment::FoloSegmentModel;
use crate::semseg::FoloSemSegModel;
use crate::test_util::f32v;

/// Name, bits and gradient flag of every tensor.
fn tensors(m: &dyn Module) -> Vec<(String, Vec<u32>, bool)> {
    let bits = |t: &Tensor| f32v(t).into_iter().map(f32::to_bits).collect();
    m.named_tensors().into_iter().map(|t| (t.name, bits(&t.tensor), t.tensor.requires_grad())).collect()
}

/// Adds a little to every value, also to a bias of 0 and a scale of 1: a tensor that a load skips then differs.
fn move_all(m: &dyn Module, seed: u64) {
    let _g = no_grad();
    let (before, mut rng) = (tensors(m), Rng::seed(seed));
    for t in m.named_tensors() {
        let step = Tensor::rand_uniform(t.tensor.shape().clone(), 0.001, 0.01, &mut rng);
        init::copy_(&t.tensor, &t.tensor.add(&step).unwrap()).unwrap();
    }
    for ((name, now, _), (_, old, _)) in tensors(m).iter().zip(&before) {
        assert!(now.iter().zip(old).all(|(a, b)| a != b), "{name} still has a start value");
    }
}

/// What the tests need of a task model.
struct Task<M> {
    new: fn(&ModelConfig) -> M,
    outputs: fn(&M, &Tensor) -> Vec<Tensor>,
    fuse: fn(&mut M),
    save: fn(&M, &Path),
    open: fn(&Path) -> M,
    onnx: fn(&M) -> Vec<u8>,
}

macro_rules! task {
    ($model:ident, $new:expr, $outputs:expr) => {
        Task::<$model> {
            new: $new,
            outputs: $outputs,
            fuse: |m| m.fuse().unwrap(),
            save: |m, path| m.save(path).unwrap(),
            open: |path| $model::open(path).unwrap(),
            onnx: |m| m.to_onnx(&OnnxOptions::new(64)).unwrap().bytes,
        }
    };
}

impl<M: Module> Task<M> {
    /// An opened model has the tensors and outputs of the saved one, and writes the same file and ONNX graph.
    fn check(&self) {
        let dir = TestDir::new("task-open");
        let (path, again) = (dir.join("saved.folo"), dir.join("again.folo"));
        let x = random_images([1, 3, 64, 64], 4);
        let outputs = |m: &M| -> Vec<_> { (self.outputs)(m, &x).iter().map(f32v).collect() };
        for cfg in configs(2) {
            let mut model = (self.new)(&cfg);
            randomize(&model, 7);
            move_all(&model, 8);
            model.eval();
            for fused in [false, true] {
                if fused {
                    (self.fuse)(&mut model);
                }
                let what = format!("{}, fused: {fused}", cfg.family);
                (self.save)(&model, &path);
                let back = (self.open)(&path);
                let (got, want) = (tensors(&back), tensors(&model));
                assert_eq!(got.len(), want.len(), "{what}: number of tensors");
                for (a, b) in got.iter().zip(&want) {
                    assert!(a == b, "{what}: {} is not {}", a.0, b.0);
                }
                assert!(outputs(&back) == outputs(&model), "{what}: outputs");
                // The files also hold the names of all tensors, the classes and the settings.
                (self.save)(&back, &again);
                assert!(std::fs::read(&again).unwrap() == std::fs::read(&path).unwrap(), "{what}: file");
                if fused {
                    assert!((self.onnx)(&back) == (self.onnx)(&model), "{what}: ONNX");
                }
            }
        }
    }
}

#[test]
fn an_opened_segmentation_model_is_the_saved_one() {
    let new = |c: &ModelConfig| FoloSegmentModel::new(c, &mut Rng::seed(6)).unwrap();
    task!(FoloSegmentModel, new, |m, x| {
        let y = m.forward(x).unwrap();
        vec![y.detect.head.box_raw, y.detect.head.cls_raw, y.coef_raw, y.protos]
    })
    .check();
}

#[test]
fn an_opened_pose_model_is_the_saved_one() {
    let new = |c: &ModelConfig| FoloPoseModel::new(c, KeypointLayout::coco(), &mut Rng::seed(6)).unwrap();
    task!(FoloPoseModel, new, |m, x| {
        let y = m.forward(x).unwrap();
        vec![y.detect.head.box_raw, y.detect.head.cls_raw, y.kpt_raw]
    })
    .check();
}

#[test]
fn an_opened_semantic_segmentation_model_is_the_saved_one() {
    let new = |c: &ModelConfig| FoloSemSegModel::new(c, &mut Rng::seed(6)).unwrap();
    task!(FoloSemSegModel, new, |m, x| vec![m.forward(x).unwrap()]).check();
}

fn depth(c: &ModelConfig) -> FoloDepthModel {
    FoloDepthModel::new(c, DepthRange { min_depth: 0.5, max_depth: 12.0 }, &mut Rng::seed(6)).unwrap()
}

#[test]
fn an_opened_depth_model_is_the_saved_one() {
    task!(FoloDepthModel, depth, |m, x| vec![m.forward(x).unwrap()]).check();
}

#[test]
fn an_opened_classifier_is_the_saved_one() {
    let new = |c: &ModelConfig| FoloClassifier::new(c).unwrap();
    task!(FoloClassifier, new, |m, x| vec![m.forward(x).unwrap()]).check();
}

#[test]
fn an_opened_obb_model_is_the_saved_one() {
    // Oriented boxes do not support the IoU head of the shared v2 config.
    let new = |c: &ModelConfig| {
        let c = if c.is_v2() { ModelConfig::new_v2("n", 2).unwrap() } else { c.clone() };
        FoloObbModel::new(&c).unwrap()
    };
    task!(FoloObbModel, new, |m, x| {
        let y = m.forward(x).unwrap().main;
        vec![y.box_raw, y.cls_raw, y.angle_raw]
    })
    .check();
}

/// Whether the convolutions of the head are all zero.
fn head_is_zero(det: &Detector) -> bool {
    let mut weights = det.named_tensors();
    weights.retain(|t| t.name.starts_with("head.") && t.name.ends_with("conv.weight"));
    assert!(!weights.is_empty());
    weights.iter().all(|t| f32v(&t.tensor).iter().all(|&v| v == 0.0))
}

#[test]
fn only_training_draws_the_weights_of_the_detector() {
    let dir = TestDir::new("task-open-purpose");
    let path = dir.join("depth.folo");
    for cfg in configs(2) {
        depth(&cfg).save(&path).unwrap();
        let file = FoloFile::open(&path).unwrap();
        let (mut rng, start) = (Rng::seed(3), Rng::seed(3));
        let zeros = Detector::for_task_file(&file, &cfg, Purpose::Inference, &mut rng).unwrap();
        assert!(head_is_zero(&zeros) && rng == start);
        let drawn = Detector::for_task_file(&file, &cfg, Purpose::Training, &mut rng).unwrap();
        let fresh = Detector::from_model_config(&cfg, &mut Rng::seed(3)).unwrap();
        assert!(tensors(&drawn) == tensors(&fresh) && rng != start);

        // A depth model does not use the head of its detector, so a load leaves it as it was built.
        for (purpose, zero) in [(Purpose::Inference, true), (Purpose::Training, false)] {
            let model = FoloDepthModel::from_file(&file, purpose).unwrap();
            assert_eq!(head_is_zero(model.detector()), zero);
        }
    }
}

#[test]
fn refused_settings_draw_nothing() {
    let (mut rng, start) = (Rng::seed(3), Rng::seed(3));
    let head = ClassifyHeadConfig { dropout: 1.0, ..Default::default() };
    for cfg in configs(2) {
        assert!(FoloClassifier::with_rng(&cfg, head, &mut rng).is_err());
        assert!(FoloObbModel::with_rng(&ModelConfig { dfl_margin: 1, ..cfg }, &mut rng).is_err());
    }
    assert!(rng == start);
}
