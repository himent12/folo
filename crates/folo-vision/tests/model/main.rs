//! Consolidated model integration test binary: FOLO v1 (`folo-*`), FOLO v2-Iso (`folo2-*`),
//! end-to-end `folo2` training/export/prediction, ONNX export, and NMS-free `o2o` head.

mod class_transfer;
#[path = "../common/mod.rs"]
mod common;
mod depth_onnx;
mod o2o;
mod onnx;
mod onnx_tasks;
mod task_onnx;
mod v1;
mod v2;
mod v2_e2e;
mod v2_fdr_mhc;
mod v2_frontier;
mod v2_frontier_f16;
mod v2_frontier_lut1;
mod v2_multiscale;
mod v2_vit_sta;
mod v2_vit_sta_flagship;
mod v2_vit_sta_grad_ckpt;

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

pub(crate) fn vit_cfg(scale: &str, nc: usize, vit: &str) -> FoloV2Config {
    v2_cfg(scale, nc).with_vit_backbone(Some(vit.into()))
}

pub(crate) fn custom_vit_spec(
    dim: usize,
    window_size: usize,
    num_register_tokens: usize,
    base_grid: usize,
) -> folo_vision::model::v2::VitBackboneSpec {
    folo_vision::model::v2::VitBackboneSpec {
        name: "custom",
        dim,
        depth: 2,
        heads: 2,
        mlp_ratio: 2,
        patch_size: 16,
        window_size,
        global_layers: [1, 0, 0, 0],
        num_global_layers: 1,
        num_register_tokens,
        base_grid,
        tap_layers: [0, 0, 1],
        sta_channels: [dim / 4, dim / 2, dim / 2],
    }
}

pub(crate) fn vit_bb_pair(
    spec: folo_vision::model::v2::VitBackboneSpec,
    out_ch: [usize; 4],
    dev: folo_core::Device,
    rng: &mut CoreRng,
) -> (folo_vision::model::v2::VitStaBackbone, folo_vision::model::v2::VitStaBackbone) {
    use folo_vision::model::{blocks::Init, v2::VitStaBackbone};
    let cpu = VitStaBackbone::new(spec, 3, out_ch, &mut Init::new(rng)).unwrap();
    let mut gpu = VitStaBackbone::new(spec, 3, out_ch, &mut Init::new(rng)).unwrap();
    copy_module_tensors(&gpu, &cpu);
    gpu.to_device(dev).unwrap();
    (cpu, gpu)
}

/// Mean-squared surrogate loss over a v2 head's box and class logits.
pub(crate) fn v2_loss(o: &folo_vision::model::v2::HeadOutputV2, cast_f32: bool) -> Tensor {
    pyr_mean_sq(&[&o.box_raw, &o.cls_raw], cast_f32)
}

/// Build an [`folo_vision::train::AutoBatchRequest`] from `cfg` with no optional teacher/VFM overrides.
pub(crate) fn auto_batch_req(
    cfg: &folo_vision::TrainConfig,
    nc: usize,
    n: usize,
) -> folo_vision::train::AutoBatchRequest {
    folo_vision::train::AutoBatchRequest::from_train_config(cfg, nc, n, None, None, None).unwrap()
}

/// Run `bb.forward_pyramid(x)` (optionally under AMP) and return its 5 pyramid tensors plus backward grads.
pub(crate) fn bb_pyr_grads(
    bb: &folo_vision::model::v2::VitStaBackbone,
    x: &Tensor,
    amp: bool,
    scale: f32,
) -> ([Tensor; 5], folo_core::Grads) {
    let (p2, p3, p4, p5, gs) =
        if amp { folo_core::with_autocast(true, || bb.forward_pyramid(x)) } else { bb.forward_pyramid(x) }
            .unwrap();
    let loss = pyr_mean_sq(&[&p2, &p3, &p4, &p5, &gs], amp);
    let loss = if scale == 1.0 { loss } else { loss.mul_scalar(scale).unwrap() };
    ([p2, p3, p4, p5, gs], loss.backward().unwrap())
}

/// Check forward, optional input-gradient, and parameter-gradient parity between a reference and
/// gradient-checkpointed [`FoloV2Model`].
#[allow(clippy::too_many_arguments)]
#[track_caller]
pub(crate) fn check_v2_ckpt_parity(
    m_ref: &FoloV2Model,
    m_ckpt: &FoloV2Model,
    x_base: &Tensor,
    amp: bool,
    fwd_tol: f32,
    dx_tol: Option<f32>,
    grad_tol: f32,
    backbone_only: bool,
    tag: &str,
) {
    let strict_cpu_f32 = !amp && x_base.device().is_cpu();
    let to_f32 = |t: &Tensor| if strict_cpu_f32 { f32s(t) } else { f32_host(t) };
    let scale = if amp { folo_nn::GradScaler::new().scale() as f32 } else { 1.0 };
    let (xr, xc) = (x_base.detach().requires_grad_(), x_base.detach().requires_grad_());
    let fwd = |m: &FoloV2Model, x: &Tensor| {
        if amp { folo_core::with_autocast(true, || m.forward(x)) } else { m.forward(x) }.unwrap()
    };
    let (or, oc) = (fwd(m_ref, &xr), fwd(m_ckpt, &xc));
    assert!(max_abs_diff(&to_f32(&or.box_raw), &to_f32(&oc.box_raw)) < fwd_tol, "{tag} box_raw diff");
    assert!(max_abs_diff(&to_f32(&or.cls_raw), &to_f32(&oc.cls_raw)) < fwd_tol, "{tag} cls_raw diff");
    let bwd = |o: &folo_vision::model::v2::HeadOutputV2| {
        let l = v2_loss(o, amp);
        if scale == 1.0 { l } else { l.mul_scalar(scale).unwrap() }.backward().unwrap()
    };
    let (gr, gc) = (bwd(&or), bwd(&oc));
    if let Some(tol) = dx_tol {
        let read = |t: &Tensor| {
            let v = to_f32(t);
            if scale == 1.0 { v } else { v.into_iter().map(|x| x / scale).collect() }
        };
        let d = max_abs_diff(&read(gr.get(&xr).unwrap()), &read(gc.get(&xc).unwrap()));
        assert!(d < tol, "{tag} dx grad diff={d}");
    }
    if backbone_only {
        assert_grad_parity(&m_ref.backbone, &m_ckpt.backbone, &gr, &gc, scale, grad_tol, true, tag);
    } else {
        assert_grad_parity(m_ref, m_ckpt, &gr, &gc, scale, grad_tol, true, tag);
    }
}

#[track_caller]
pub(crate) fn check_f16_plans(
    m_ref: &FoloV2Model,
    shapes: &[(usize, usize)],
    dev: folo_core::Device,
    seed_base: u64,
    ref_on_gpu: bool,
    tag: &str,
) {
    let mut m_gpu_ref = ref_on_gpu.then(|| {
        let mut r = m_ref.fused_eval_clone().unwrap();
        r.to_device(dev).unwrap();
        r
    });
    let mut m_f16 = m_ref.fused_eval_clone().unwrap();
    m_f16.to_dtype(DType::F16).unwrap();
    m_f16.to_device(dev).unwrap();
    m_f16.set_forward_plans(true);
    let _g = no_grad();
    for &(h, w) in shapes {
        let x_c = rand_img_tensor(1, h, w, seed_base + h as u64 + w as u64);
        let x_g = x_c.to_device(dev).unwrap();
        let ref_out = match m_gpu_ref.as_mut() {
            Some(g) => g.forward(&x_g).unwrap(),
            None => m_ref.forward(&x_c).unwrap(),
        };
        let x_f16 = x_g.to_dtype(DType::F16).unwrap();
        let before = m_f16.plan_replays();
        let (r0, r1, r2) =
            (m_f16.forward(&x_f16).unwrap(), m_f16.forward(&x_f16).unwrap(), m_f16.forward(&x_f16).unwrap());
        assert!(
            m_f16.plan_replays() > before,
            "{tag} {h}x{w} ForwardPlans refused: {:?}",
            m_f16.plan_refusal()
        );
        let (ref_box, r0_box, r0_cls) =
            (f32_host(&ref_out.box_raw), f32_host(&r0.box_raw), f32_host(&r0.cls_raw));
        for (i, (r, rtag)) in [(&r0, "r0"), (&r1, "r1"), (&r2, "r2")].into_iter().enumerate() {
            let (b, c) = (f32_host(&r.box_raw), f32_host(&r.cls_raw));
            let d = max_abs_diff(&ref_box, &b);
            assert!(d < 5e-2, "{tag} {h}x{w} {rtag} f16 vs ref box diff={d}");
            if i > 0 {
                assert_slice_bits_eq(&r0_box, &b, &format!("{tag} {h}x{w} {rtag} f16 plan box"));
                assert_slice_bits_eq(&r0_cls, &c, &format!("{tag} {h}x{w} {rtag} f16 plan cls"));
            }
        }
    }
}

pub(crate) fn pyr_mean_sq(tensors: &[&Tensor], cast_f32: bool) -> Tensor {
    tensors
        .iter()
        .map(|t| if cast_f32 { mean_sq_f32(t) } else { mean_sq(t) })
        .reduce(|a, b| a.add(&b).unwrap())
        .unwrap()
}

pub(crate) fn copy_module_tensors(dst: &dyn Module, src: &dyn Module) {
    for (s, d) in src.named_tensors().into_iter().zip(dst.named_tensors()) {
        assert_eq!(s.name, d.name);
        folo_nn::init::copy_(&d.tensor, &s.tensor).unwrap();
    }
}

#[track_caller]
pub(crate) fn assert_pyr_close(a: &[&Tensor; 5], b: &[&Tensor; 5], tol: f32, tag: &str) {
    for (lvl, (x, y)) in ["p2", "p3", "p4", "p5", "gs"].into_iter().zip(a.iter().zip(b)) {
        let d = max_abs_diff(&f32_host(x), &f32_host(y));
        assert!(d < tol, "{tag} {lvl} diff={d}");
    }
}

#[allow(clippy::too_many_arguments)]
#[track_caller]
pub(crate) fn assert_grad_parity(
    m_ref: &dyn Module,
    m_cmp: &dyn Module,
    g_ref: &folo_core::Grads,
    g_cmp: &folo_core::Grads,
    scale: f32,
    tol: f32,
    require_all: bool,
    tag: &str,
) {
    let read = |t: &Tensor| -> Vec<f32> {
        let v = f32_host(t);
        if scale == 1.0 { v } else { v.into_iter().map(|x| x / scale).collect() }
    };
    for ((name, pr), (_, pc)) in m_ref.named_parameters().into_iter().zip(m_cmp.named_parameters()) {
        match (g_ref.get(&pr), g_cmp.get(&pc)) {
            (Some(gr), Some(gc)) => {
                let (dr, dc) = (read(gr), read(gc));
                assert!(dc.iter().all(|v| v.is_finite()), "{tag} non-finite grad `{name}`");
                let d = max_abs_diff(&dr, &dc);
                assert!(d < tol, "{tag} grad diff `{name}`: {d}");
            }
            (None, None) if !require_all => {}
            (a, b) => {
                panic!("{tag} grad presence mismatch `{name}`: ref={} cmp={}", a.is_some(), b.is_some())
            }
        }
    }
}

pub(crate) fn zero_v2_cls_bias(m: &FoloV2Model) {
    let zero = |b: &Option<Tensor>| {
        if let Some(b) = b {
            folo_nn::init::copy_(b, &Tensor::zeros(b.dims())).unwrap();
        }
    };
    m.head.levels.iter().for_each(|l| zero(&l.cls_branch.out.bias));
    m.head.o2o_cls.iter().flatten().for_each(|l| zero(&l.cls_branch.out.bias));
}

#[track_caller]
pub(crate) fn assert_std_group(sg: &folo_nn::optim::StandardGroups, target: &str, names: &[&str]) {
    for &want in names {
        let (in_bn, in_bias, in_decay) = (
            sg.bn.iter().any(|(n, _)| n == want),
            sg.bias.iter().any(|(n, _)| n == want),
            sg.decay.iter().any(|(n, _)| n == want),
        );
        let ok = match target {
            "bn" => in_bn && !in_decay && !in_bias,
            "bias" => in_bias && !in_decay && !in_bn,
            "decay" => in_decay && !in_bn && !in_bias,
            _ => unreachable!(),
        };
        assert!(ok, "expected `{want}` in StandardGroups::{target}");
    }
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
    common::activate_v2_attention(m, rng, 0.25);
}

fn activate_frontier(m: &FoloV2Model, seed: u64, include_pad: bool) {
    let mut rng = CoreRng::seed(seed);
    common::activate_v2_attention(m, &mut rng, 0.25);
    common::activate_v2_mhc_fdr(m, &mut rng, include_pad, 1.2, 0.12, 0.18, 0.12, 0.10, 0.25);
}

fn activate_mhc_fdr(m: &FoloV2Model, rng: &mut CoreRng, mix: f32, proj: f32) {
    if let Some(mhc) = &m.neck.mhc_mix {
        assert_eq!(mhc.mix_logits.dims(), [9]);
    }
    common::activate_v2_mhc_fdr(m, rng, false, mix, proj, 0.18, 0.12, 0.10, 0.25);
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
        let check = |field, x, y| {
            let (xv, yv, label) = (f32_host(x), f32_host(y), format!("{tag} {mode}.{field}"));
            if tol == 0.0 {
                assert_slice_bits_eq(&xv, &yv, &label);
            } else {
                assert_rel_close(&xv, &yv, tol, &label);
            }
        };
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

/// Save unfused, verify reload, fuse, verify fuse parity + fused export/reload; returns `(unfused_path, fused_path, fused_model, fused_heads)`.
#[track_caller]
pub(crate) fn check_v2_io_and_fuse(
    dir: &folo_test_support::TestDir,
    tag: &str,
    m: &FoloV2Model,
    x: &Tensor,
) -> (
    std::path::PathBuf,
    std::path::PathBuf,
    FoloV2Model,
    (folo_vision::model::v2::HeadOutputV2, folo_vision::model::v2::HeadOutputV2),
) {
    use folo_nn::io::{FloatDType, ModelFile, Purpose};
    let h0 = run_v2_both_heads(m, x);
    assert!(h0.0.aux_box_raw.is_empty() && h0.1.aux_box_raw.is_empty(), "{tag}");
    let unfused_path = dir.path().join(format!("{tag}_unfused.folo"));
    m.save(&unfused_path).unwrap();
    let (reloaded, rep) =
        FoloV2Model::from_file(&ModelFile::open(&unfused_path).unwrap(), Purpose::Training).unwrap();
    assert!(rep.skipped.is_empty() && rep.missing.is_empty() && reloaded.config() == m.config(), "{tag}");
    reloaded.eval();
    assert_v2_heads_close(&h0, &run_v2_both_heads(&reloaded, x), 0.0, &format!("{tag} reload"));
    let opened_unfused = FoloV2Model::open(&unfused_path).unwrap();
    assert_eq!(opened_unfused.config(), m.config(), "{tag} open unfused config");
    assert_v2_heads_close(&h0, &run_v2_both_heads(&opened_unfused, x), 0.0, &format!("{tag} open unfused"));

    let fused = m.fused_eval_clone().unwrap();
    let h1 = run_v2_both_heads(&fused, x);
    assert_v2_heads_close(&h0, &h1, 1e-4, &format!("{tag} fuse"));
    let fused_path = dir.path().join(format!("{tag}_fused.folo"));
    fused.export(&fused_path, FloatDType::F32).unwrap();
    let inf = FoloV2Model::from_file_for_inference(
        &ModelFile::open(&fused_path).unwrap(),
        folo_core::Device::Cpu,
        DType::F32,
    )
    .unwrap();
    assert!(inf.is_fused() && inf.config() == m.config(), "{tag}");
    assert_v2_heads_close(&h1, &run_v2_both_heads(&inf, x), 0.0, &format!("{tag} fused reload"));
    (unfused_path, fused_path, fused, h1)
}

/// Run a 1-epoch v2 `Trainer`, verify `FoloV2Model::open` round-trip, then verify `--weights` transfer inherits the v2 config.
#[track_caller]
pub(crate) fn run_v2_train_and_inherit(
    dir: &folo_test_support::TestDir,
    tcfg: folo_vision::TrainConfig,
    inherit_from: Option<std::path::PathBuf>,
    ds: &folo_data::synthetic::SyntheticConfig,
) -> (ModelConfig, folo_vision::Trainer) {
    use folo_api::RunStatus;
    use folo_nn::io::ModelFile;
    use folo_vision::{TrainOptions, Trainer};
    let mut trainer = Trainer::new(tcfg, synth_train_data(ds), train_opts(Some(dir)).0).unwrap();
    assert_eq!((trainer.run().unwrap().status, trainer.epochs_completed()), (RunStatus::Completed, 1));
    let last = dir.path().join("weights/last.folo");
    let saved_mc = ModelFile::open(&last).unwrap().metadata().config.clone();
    let opened = FoloV2Model::open(&last).unwrap();
    assert_eq!(opened.config(), &FoloV2Config::from_model_config(&saved_mc).unwrap());
    let opts = TrainOptions { weights: Some(inherit_from.unwrap_or(last)), ..Default::default() };
    let t_inh = Trainer::new(tiny_v2(1, 2), synth_train_data(ds), opts).unwrap();
    (saved_mc, t_inh)
}

#[track_caller]
pub(crate) fn check_v2_step0_transfer(
    dir: &folo_test_support::TestDir,
    file_name: &str,
    legacy: &FoloV2Model,
    target_cfg: FoloV2Config,
    seed: u64,
    x: &Tensor,
    tag: &str,
) {
    use folo_nn::io::ModelFile;
    let path = dir.path().join(file_name);
    legacy.save(&path).unwrap();
    let tr = v2_model(target_cfg, Some(seed));
    assert!(!tr.transfer_from(&ModelFile::open(&path).unwrap()).unwrap().loaded.is_empty());
    tr.eval();
    let (o_leg, o_tr) = {
        let _g = no_grad();
        (legacy.forward(x).unwrap(), tr.forward(x).unwrap())
    };
    assert_rel_close(&f32s(&o_leg.box_raw), &f32s(&o_tr.box_raw), 1e-5, &format!("{tag} step-0 box"));
    assert_rel_close(&f32s(&o_leg.cls_raw), &f32s(&o_tr.cls_raw), 1e-5, &format!("{tag} step-0 cls"));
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

    for (fused, dtype) in [(false, DType::F32), (true, DType::F32), (true, DType::F16)] {
        let mut reference = Detector::new(&config).unwrap();
        let mut bytes = Vec::new();
        if fused {
            source.fuse().unwrap();
            source.to_dtype(dtype).unwrap();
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
            let native = Detector::from_file_for_inference(&file, Device::Cpu, dtype).unwrap();
            assert_same_state(&native, &source);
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
fn folo2_legacy_strict_inference_matches_seeded_load() {
    check_strict_inference_load(v2_cfg("n", 3).with_spec(2).to_model_config().unwrap());
}

#[test]
fn folo2_strict_inference_requires_both_fused_rep_tensors() {
    use folo_nn::io::{ModelFile, Purpose, safetensors};

    let model = v2_fused(v2_cfg("n", 3));
    let meta = model.metadata().unwrap().to_map();
    for suffix in ["weight", "bias"] {
        let missing = format!("backbone.stage2.rep0.conv.{suffix}");
        let mut tensors = model.state();
        tensors.retain(|(name, _)| name != &missing);
        let mut bytes = Vec::new();
        safetensors::write(&mut bytes, Some(&meta), &tensors).unwrap();
        let file = ModelFile::from_bytes(bytes).unwrap();
        assert!(matches!(FoloV2Model::from_file(&file, Purpose::Inference),
            Err(folo_nn::Error::Load(msg)) if msg.contains(&missing)));
    }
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
