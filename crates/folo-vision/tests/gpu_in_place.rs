//! A fused folo-n eval forward on the GPU reads its concatenations and channel slices in place: at batch 1 it
//! encodes no buffer copy, and it matches the CPU.

mod common;

use common::gpu::{close_tensor, gpu};
use folo_core::rng::Rng;
use folo_core::{Tensor, no_grad};
use folo_nn::Module;
use folo_vision::model::{FoloModel, ModelConfig};

#[test]
fn fused_forward_reads_concatenations_in_place() {
    let Some((dev, ctx)) = gpu() else { return };
    let _g = no_grad();
    let mut m = FoloModel::new(ModelConfig::new("n", 4).unwrap()).unwrap();
    m.eval();
    m.fuse().unwrap();
    let x = Tensor::rand_uniform([1, 3, 96, 64], 0.0, 1.0, &mut Rng::seed(1));
    let want = m.forward(&x).unwrap();
    m.to_device(dev).unwrap();
    let xg = x.to_device(dev).unwrap();
    m.forward(&xg).unwrap();
    ctx.trace_begin();
    let got = m.forward(&xg).unwrap();
    let names: Vec<&str> = ctx.trace_end().iter().map(|o| o.name).collect();
    assert_eq!(names.iter().filter(|n| **n == "copy").count(), 0, "buffer copies: {names:?}");
    assert!(names.iter().any(|n| n.ends_with("gemm_cat")), "no in-place concat: {names:?}");
    close_tensor(&got.box_raw, &want.box_raw, 2e-3, 2e-3, "box_raw");
    close_tensor(&got.cls_raw, &want.cls_raw, 2e-3, 2e-3, "cls_raw");
}
