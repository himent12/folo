//! Consolidated model integration test binary: FOLO v1 (`folo-*`), FOLO v2-Iso (`folo2-*`),
//! end-to-end `folo2` training/export/prediction, ONNX export, and NMS-free `o2o` head.

mod class_transfer;
#[path = "../common/mod.rs"]
mod common;
mod o2o;
mod onnx;
mod v1;
mod v2;
mod v2_e2e;
mod v2_fdr_mhc;
mod v2_frontier;
mod v2_frontier_f16;
mod v2_frontier_lut1;

pub(crate) use common::*;
pub(crate) use folo_core::rng::Rng as CoreRng;
pub(crate) use folo_core::{DType, Tensor, no_grad};
pub(crate) use folo_nn::Module;
pub(crate) use folo_vision::model::v2::{FoloV2Config, FoloV2Model};
pub(crate) use folo_vision::model::{FoloModel, HeadMode, ModelConfig};
pub(crate) use folo_vision::nms::NmsConfig;

pub(crate) fn v1_model(scale: &str, nc: usize) -> FoloModel {
    FoloModel::new(ModelConfig::new(scale, nc).unwrap()).unwrap()
}

pub(crate) fn v1_head_cfg(scale: &str, nc: usize, head: &str) -> ModelConfig {
    let mut c = ModelConfig::new(scale, nc).unwrap();
    c.head = head.into();
    c
}

pub(crate) fn v2_cfg(scale: &str, nc: usize) -> FoloV2Config {
    FoloV2Config::new(scale, nc).unwrap()
}

pub(crate) fn v2_model(cfg: FoloV2Config, seed: Option<u64>) -> FoloV2Model {
    match seed {
        Some(s) => FoloV2Model::with_rng(cfg, &mut CoreRng::seed(s)).unwrap(),
        None => FoloV2Model::new(cfg).unwrap(),
    }
}

pub(crate) fn v2_fused(cfg: FoloV2Config) -> FoloV2Model {
    let mut m = v2_model(cfg, None);
    m.fuse().unwrap();
    m
}

pub(crate) fn mean_sq(t: &Tensor) -> Tensor {
    t.square().unwrap().mean_all().unwrap()
}

pub(crate) fn mean_sq_f32(t: &Tensor) -> Tensor {
    mean_sq(&t.to_dtype(DType::F32).unwrap())
}

pub(crate) fn unif(rng: &mut CoreRng, dims: impl Into<folo_core::Shape>, lim: f32) -> Tensor {
    Tensor::rand_uniform(dims, -lim, lim, rng)
}

fn frontier_cfg(scale: &str, nc: usize, aifi: usize) -> FoloV2Config {
    v2_cfg(scale, nc)
        .with_wide_p5(true)
        .with_spatial_pe(true)
        .with_area_attn(true)
        .with_aifi_layers(aifi)
        .with_fdr_loops(1)
        .with_fdr_cls_ctx(true)
        .with_mhc_neck(true)
}

fn activate_attention(m: &FoloV2Model, rng: &mut CoreRng) {
    let mut gates = |a: &Tensor, b: &Tensor, channels| {
        for gamma in [a, b] {
            folo_nn::init::copy_(gamma, &unif(rng, [channels], 0.25)).unwrap();
        }
    };
    if let Some(aa) = &m.backbone.area_attn {
        gates(&aa.gamma1, &aa.gamma2, aa.channels);
    }
    for blk in m.backbone.aifi.items() {
        gates(&blk.gamma1, &blk.gamma2, blk.channels);
    }
}

// Preserve the random draw order across the attention, optional pad, neck and FDR stages.
fn activate_frontier(m: &FoloV2Model, seed: u64, include_pad: bool) {
    let mut rng = CoreRng::seed(seed);
    activate_attention(m, &mut rng);
    if include_pad {
        for pad in [&m.neck.pad_p3, &m.neck.pad_p4].into_iter().flatten() {
            let w = &pad.proj.weight;
            folo_nn::init::copy_(w, &unif(&mut rng, w.shape().clone(), 0.1)).unwrap();
        }
    }
    activate_mhc_fdr(m, &mut rng, 1.2, 0.12);
}

fn activate_mhc_fdr(m: &FoloV2Model, rng: &mut CoreRng, mix: f32, proj: f32) {
    let mut fill = |t: &Tensor, lim| folo_nn::init::copy_(t, &unif(rng, t.shape().clone(), lim)).unwrap();
    if let Some(mhc) = &m.neck.mhc_mix {
        assert_eq!(mhc.mix_logits.dims(), [9]);
        fill(&mhc.mix_logits, mix);
        for lin in &mhc.proj_out {
            fill(&lin.weight, proj);
            fill(lin.bias.as_ref().unwrap(), 0.1);
        }
    }
    if let Some(fdr) = &m.head.fdr {
        if let Some(cp) = &fdr.cls_proj {
            fill(&cp.weight, 0.18);
        }
        for delta in [&fdr.box_delta, &fdr.cls_delta] {
            fill(&delta.weight, 0.12);
            fill(delta.bias.as_ref().unwrap(), 0.12);
        }
        if let Some(iou) = &fdr.iou_delta {
            fill(&iou.weight, 0.12);
            fill(iou.bias.as_ref().unwrap(), 0.10);
        }
        for s in fdr.steps.items() {
            fill(&s.step_gamma, 0.25);
            fill(&s.bias, 0.1);
        }
    }
}
