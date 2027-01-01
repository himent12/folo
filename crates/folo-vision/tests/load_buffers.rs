//! The layers that a strict load fills do not come from the CPU buffer cache. Otherwise their memory goes there when the
//! model moves to a GPU, and stays. Dropping the model returns the same tensors, so this test needs no GPU. It is alone in
//! its file because the cache belongs to the whole process.

use folo_core::cpu::{buffer_cache_bytes, clear_buffer_cache};
use folo_core::rng::Rng;
use folo_nn::io::ModelConfig;
use folo_test_support::TestDir;
use folo_vision::model::v2::{FoloV2Config, FoloV2Model};
use folo_vision::segment::FoloSegmentModel;
use folo_vision::{Detector, FoloModel};

/// What the cache holds after `load` opened and dropped a model on a thread that has ended. A running thread keeps some
/// free buffers of its own, wherever they come from.
fn left_by(load: impl FnOnce() + Send) -> usize {
    clear_buffer_cache();
    std::thread::scope(|s| s.spawn(load).join()).unwrap();
    buffer_cache_bytes()
}

#[test]
fn a_loaded_model_leaves_no_weights_in_the_buffer_cache() {
    let dir = TestDir::new("load-buffers");
    let (v1, v2, task) = (dir.join("v1.folo"), dir.join("v2.folo"), dir.join("task.folo"));
    // Folding in the BatchNorm takes buffers of its own from the cache, so the files are fused.
    let mut model = FoloModel::with_rng(ModelConfig::new("n", 2).unwrap(), &mut Rng::seed(1)).unwrap();
    model.fuse().unwrap();
    model.save(&v1).unwrap();
    // This backbone has linear layers and free parameters besides convolutions.
    let config = FoloV2Config::new("s", 2).unwrap().with_vit_backbone(Some("vit_t".into()));
    let mut model = FoloV2Model::with_rng(config, &mut Rng::seed(2)).unwrap();
    model.fuse().unwrap();
    model.save(&v2).unwrap();

    // The branches that a task adds fold their BatchNorm before they are loaded, so this file is not fused.
    let config = ModelConfig::new("n", 2).unwrap();
    FoloSegmentModel::new(&config, &mut Rng::seed(3)).unwrap().save(&task).unwrap();

    for (path, left) in [
        (&v1, left_by(|| drop(Detector::open(&v1).unwrap()))),
        (&v2, left_by(|| drop(Detector::open(&v2).unwrap()))),
        (&task, left_by(|| drop(FoloSegmentModel::open(&task).unwrap()))),
    ] {
        let file = std::fs::metadata(path).unwrap().len() as usize;
        assert!(left * 10 < file, "{}: {left} of {file} bytes", path.display());
    }
}
