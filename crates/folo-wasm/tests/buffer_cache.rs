//! A model that is dropped leaves nothing in the engine's cache of free CPU buffers. The cache belongs to the whole
//! process, so this file holds a single test.

mod common;

use std::rc::Rc;

use folo_core::cpu::buffer_cache_bytes;
use folo_core::rng::Rng;
use folo_omni::{FoloOmniModel, OmniModelConfig, OmniScale, OmniWeightsMeta, write_omni_weights_to_bytes};
use folo_vision::classify::{ClassifyHeadConfig, FoloClassifier};
use folo_vision::{FoloModel, ModelConfig};
use folo_wasm::{
    BackendChoice, Classifier, DetectOptions, Detector, LoadOptions, OmniLoadOptions, OmniRuntime,
    WorldLoadOptions, WorldRuntime, WorldStepOptions,
};
use folo_world::{
    FlowWorldModel, OdeSolver, WorldActionConfig, WorldModelConfig, WorldScale, WorldWeightsMeta,
    write_world_weights_to_bytes,
};

use common::{block_on, rgba_gradient, save_to_bytes};

const SIDE: u32 = 64;
const ACTIONS: WorldActionConfig = WorldActionConfig::Discrete { num_actions: 4 };

/// Runs `call` once, then again the way a page may do it: it frees the model while the call still uses it.
fn check<M, F: Future<Output = ()>>(name: &str, model: M, call: impl Fn(Rc<M>) -> F) {
    let model = Rc::new(model);
    block_on(call(model.clone()));
    assert!(buffer_cache_bytes() > 0, "{name}: the call left nothing in the cache, so this checks nothing");
    let last = call(model.clone());
    drop(model);
    block_on(last);
    assert_eq!(buffer_cache_bytes(), 0, "{name}: bytes in the cache after the model is gone");
}

#[test]
fn a_dropped_model_empties_the_buffer_cache() {
    let rgba = &rgba_gradient(SIDE, SIDE);
    let options =
        || LoadOptions { backend: BackendChoice::Cpu, model_id: None, imgsz: Some(SIDE), precision: None };

    let m = FoloModel::with_rng(ModelConfig::new("n", 3).unwrap(), &mut Rng::seed(1)).unwrap();
    let bytes = save_to_bytes("wasm-cache", "detect.folo", |p| m.save(p).unwrap());
    drop(m);
    check("detector", block_on(Detector::load(bytes, options())).unwrap(), |d| async move {
        d.detect(rgba, SIDE, SIDE, DetectOptions::default()).await.unwrap();
    });

    let head = ClassifyHeadConfig { embed: 64, dropout: 0.0 };
    let m = FoloClassifier::with_rng(&ModelConfig::new("n", 3).unwrap(), head, &mut Rng::seed(2)).unwrap();
    let bytes = save_to_bytes("wasm-cache", "classify.folo", |p| m.save(p).unwrap());
    drop(m);
    check("task model", block_on(Classifier::load(bytes, options())).unwrap(), |c| async move {
        c.predict(rgba, SIDE, SIDE, Default::default()).await.unwrap();
    });

    let cfg = WorldModelConfig::new(WorldScale::TinyTest, [SIDE, SIDE], 2, ACTIONS);
    let m = FlowWorldModel::new(cfg.clone(), &mut Rng::seed(3)).unwrap();
    let meta = WorldWeightsMeta::new(cfg, OdeSolver::Euler, 1, None).unwrap();
    let bytes = write_world_weights_to_bytes(&m, &meta, None).unwrap();
    drop(m);
    let opts = WorldLoadOptions { backend: BackendChoice::Cpu, ..Default::default() };
    check("world model", block_on(WorldRuntime::load(bytes, opts)).unwrap(), |w| async move {
        w.reset_rgba(&[rgba], SIDE, SIDE, Some(1)).unwrap();
        w.step_discrete(1, WorldStepOptions::default()).await.unwrap();
    });

    let cfg = OmniModelConfig::new(OmniScale::TinyTest, [SIDE as usize; 2], 3, 2, ACTIONS);
    let m = FoloOmniModel::new(cfg.clone(), &mut Rng::seed(4)).unwrap();
    let meta = OmniWeightsMeta::new(cfg, OdeSolver::Euler, 1, None).unwrap();
    let bytes = write_omni_weights_to_bytes(&m, &meta, None).unwrap();
    drop(m);
    let opts = OmniLoadOptions { backend: BackendChoice::Cpu, ..Default::default() };
    check("Omni", block_on(OmniRuntime::load(bytes, opts)).unwrap(), |o| async move {
        o.detect_rgba(rgba, SIDE, SIDE, Default::default()).await.unwrap();
    });
}
