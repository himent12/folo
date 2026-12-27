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

/// Find the Python interpreter configured for ONNX parity tests.
pub(crate) fn onnx_python() -> Option<std::path::PathBuf> {
    if let Some(p) = std::env::var_os("FOLO_ONNX_PYTHON") {
        return Some(p.into());
    }
    let venv = std::env::var_os("FOLO_ONNX_VENV")
        .map_or_else(|| std::path::PathBuf::from("D:/folo-venvs/onnx"), std::path::PathBuf::from);
    ["Scripts/python.exe", "bin/python"].iter().map(|p| venv.join(p)).find(|p| p.is_file())
}

/// Download the tensor as contiguous host f32 values.
pub(crate) fn f32_host(t: &Tensor) -> Vec<f32> {
    let t = if t.dtype() == DType::F32 { t.clone() } else { t.to_dtype(DType::F32).unwrap() };
    let t = if t.device().is_cpu() { t } else { t.to_device(folo_core::Device::Cpu).unwrap() };
    f32s(&t)
}

/// Compute the maximum elementwise absolute difference of equal-length slices.
#[track_caller]
pub(crate) fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    assert!(a.iter().chain(b).all(|v| v.is_finite()), "non-finite value in parity comparison");
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

/// Run the v2 model with each detection head mode.
pub(crate) fn run_v2_both_heads(
    m: &FoloV2Model,
    x: &Tensor,
) -> (folo_vision::model::v2::HeadOutputV2, folo_vision::model::v2::HeadOutputV2) {
    let _g = no_grad();
    let run = |mode| {
        let head = m.forward_head(x, mode).unwrap();
        assert_eq!(head.iou_raw.is_some(), m.config().iou_head, "{mode:?}: unexpected IoU output");
        head
    };
    (run(HeadMode::O2m), run(HeadMode::O2o))
}

/// Compare both v2 head outputs to their matching references.
#[track_caller]
pub(crate) fn assert_v2_heads_close(
    a: &(folo_vision::model::v2::HeadOutputV2, folo_vision::model::v2::HeadOutputV2),
    b: &(folo_vision::model::v2::HeadOutputV2, folo_vision::model::v2::HeadOutputV2),
    tol: f32,
    tag: &str,
) {
    for (mode, lhs, rhs) in [("o2m", &a.0, &b.0), ("o2o", &a.1, &b.1)] {
        let check =
            |field, x, y| assert_rel_close(&f32_host(x), &f32_host(y), tol, &format!("{tag} {mode}.{field}"));
        check("box", &lhs.box_raw, &rhs.box_raw);
        check("cls", &lhs.cls_raw, &rhs.cls_raw);
        match (&lhs.iou_raw, &rhs.iou_raw) {
            (Some(x), Some(y)) => check("iou", x, y),
            (None, None) => {}
            _ => panic!("{tag} {mode}: IoU head presence changed"),
        }
    }
}

/// Compare v2 packed int8 inference against the fake-quantized reference.
#[track_caller]
pub(crate) fn check_v2_int8_fake_quant_parity(
    m: &mut FoloV2Model,
    imgs: &[Tensor],
    x: &Tensor,
    tol: f32,
    tag: &str,
) -> folo_vision::model::quant::Calibration {
    use folo_vision::model::quant::{FakeQuant, Method, calibrate_v2};
    let cal = calibrate_v2(m, || imgs.iter().cloned().map(Ok), Method::MinMax).unwrap();
    let fq_feats = {
        let _g = no_grad();
        FakeQuant::new(&cal).features_v2(m, x).unwrap()
    };
    m.set_int8(Some(cal.clone())).unwrap();
    let int8_feats = {
        let _g = no_grad();
        m.forward_features(x).unwrap()
    };
    for (lvl, (a, b)) in fq_feats.iter().zip(&int8_feats).enumerate() {
        let d = max_abs_diff(&f32s(a), &f32s(b));
        assert!(d < tol, "{tag} level {lvl} diff={d}");
    }
    cal
}

/// Convert a neural network test result into the core error type.
pub(crate) fn nn_err<T>(r: folo_nn::Result<T>) -> folo_core::Result<T> {
    r.map_err(|e| folo_core::Error::Autograd(e.to_string()))
}

fn assert_same_state(actual: &dyn Module, expected: &dyn Module) {
    let (actual, expected) = (actual.named_tensors(), expected.named_tensors());
    assert_eq!(actual.len(), expected.len());
    for (a, b) in actual.iter().zip(&expected) {
        assert_eq!((&a.name, a.kind), (&b.name, b.kind));
        let (x, y) = (&a.tensor, &b.tensor);
        assert_eq!(
            (x.dims(), x.dtype(), x.requires_grad()),
            (y.dims(), y.dtype(), y.requires_grad()),
            "{}",
            a.name
        );
        assert!(
            x.to_cpu_storage().unwrap().as_bytes() == y.to_cpu_storage().unwrap().as_bytes(),
            "{}",
            a.name
        );
    }
}

fn check_strict_inference_load(config: ModelConfig) {
    use folo_core::Device;
    use folo_nn::io::{LoadOptions, ModelFile, Purpose, Source, safetensors, write_weights};
    use folo_vision::Detector;

    let _guard = no_grad();
    let mut source = Detector::from_model_config(&config, &mut CoreRng::seed(392)).unwrap();
    randomize_bn_params(&source, 393, (0.8, 1.2), (-0.1, 0.1));
    let x = rand_img_tensor(1, 64, 96, 394);

    for fused in [false, true] {
        let mut reference = Detector::new(&config).unwrap();
        let mut bytes = Vec::new();
        if fused {
            source.fuse().unwrap();
            source.to_dtype(DType::F16).unwrap();
            write_weights(&mut bytes, &source.metadata().unwrap(), &source).unwrap();
            reference.fuse().unwrap();
        } else {
            // Distinct live and EMA weights make namespace selection observable.
            let mut tensors: Vec<_> =
                reference.named_tensors().into_iter().map(|t| (t.name, t.tensor)).collect();
            tensors.extend(source.named_tensors().into_iter().map(|t| (format!("ema.{}", t.name), t.tensor)));
            safetensors::write(&mut bytes, Some(&source.metadata().unwrap().to_map()), &tensors).unwrap();
        }
        let file = ModelFile::from_bytes(bytes).unwrap();
        reference.eval();
        let opts = LoadOptions::strict(Purpose::Inference);
        let expected = match &reference {
            Detector::V1(m) => m.load(&file, opts),
            Detector::V2(m) => m.load(&file, opts),
        }
        .unwrap();
        let (loaded, report) = Detector::from_file(&file, Purpose::Inference).unwrap();
        assert_eq!(report, expected);
        assert_eq!(report.source, if fused { Source::Model } else { Source::Ema });
        assert!(!loaded.is_training() && loaded.is_fused() == fused);
        assert_same_state(&loaded, &reference);
        let (a, b) = (loaded.forward(&x).unwrap(), reference.forward(&x).unwrap());
        assert_bits_eq(&a.head.box_raw, &b.head.box_raw, "box");
        assert_bits_eq(&a.head.cls_raw, &b.head.cls_raw, "class");
        if let Some(iou) = b.iou_raw {
            assert_bits_eq(&a.iou_raw.unwrap(), &iou, "IoU");
        }
        if fused {
            let half = Detector::from_file_for_inference(&file, Device::Cpu, DType::F16).unwrap();
            assert_same_state(&half, &source);
        }
    }
}

#[test]
fn folo_strict_inference_matches_seeded_load() {
    let mut cfg = v1_head_cfg("n", 3, "o2o");
    cfg.compact_box = true;
    check_strict_inference_load(cfg);
}

#[test]
fn folo2_strict_inference_matches_seeded_load() {
    let cfg = v2_cfg("n", 3)
        .with_head(HeadMode::O2o)
        .with_iou_head(true)
        .with_mhc_neck(true)
        .with_fdr_loops(1)
        .with_fdr_cls_ctx(true)
        .with_spatial_pe(true)
        .with_area_attn(true)
        .with_aifi_layers(1);
    check_strict_inference_load(cfg.to_model_config().unwrap());
}

#[test]
fn strict_inference_rejects_an_unfilled_fused_weight() {
    use folo_nn::io::{ModelFile, Purpose, safetensors};

    let mut model = v1_model("n", 3);
    model.fuse().unwrap();
    let mut tensors = model.state();
    let (missing, _) = tensors.pop().unwrap();
    let mut bytes = Vec::new();
    safetensors::write(&mut bytes, Some(&model.metadata().unwrap().to_map()), &tensors).unwrap();
    let file = ModelFile::from_bytes(bytes).unwrap();
    assert!(matches!(FoloModel::from_file(&file, Purpose::Inference),
        Err(folo_nn::Error::Load(msg)) if msg.contains(&missing)));
}
