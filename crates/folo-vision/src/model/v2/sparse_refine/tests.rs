use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};

use folo_core::rng::Rng;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_core::{DType, Device, Grads, Tensor, no_grad};
use folo_nn::Module;
use folo_nn::io::ModelConfig;
use folo_test_support::TestDir;

use super::*;
use crate::boxes::Xyxy;
use crate::loss::{ImageTargets, LossConfig};
use crate::model::HeadMode;
use crate::model::v2::{FoloV2Config, FoloV2Model};
use crate::nms::NmsConfig;
use crate::test_util::{
    assert_all_params_finite_nonzero, assert_tensors_close, copy_uniform, f32v, hardware_gpu,
    randomize_linear, tiny_synth_dataset,
};
use crate::train::{EpochHook, TrainConfig, TrainData, TrainOptions, Trainer};

pub(super) fn param_count(m: &dyn Module) -> usize {
    m.parameters().iter().map(Tensor::numel).sum()
}

pub(super) fn randomize_sparse(sp: &SparseQueryRefiner, rng: &mut Rng) {
    let _g = no_grad();
    for blk in sp.layers.items() {
        copy_uniform(&blk.gamma1, -0.25, 0.25, rng);
        copy_uniform(&blk.gamma2, -0.25, 0.25, rng);
    }
    randomize_linear(&sp.delta_box, 0.08, 0.05, rng);
    randomize_linear(&sp.delta_cls, 0.08, 0.05, rng);
    if let Some(di) = &sp.delta_iou {
        randomize_linear(di, 0.08, 0.05, rng);
    }
}

pub(super) fn randomize_iter_gammas(sp: &SparseQueryRefiner, rng: &mut Rng) {
    let _g = no_grad();
    for g in sp.iter_gammas() {
        copy_uniform(g, -0.25, 0.25, rng);
    }
}

pub(super) fn small_refiner_raw(
    layers: usize,
    iterative: bool,
    reg_max: usize,
    nc: usize,
    iou: bool,
    rng: &mut Rng,
) -> SparseQueryRefiner {
    SparseQueryRefiner::new(
        [8, 12, 16],
        [8, 16, 32],
        16,
        layers,
        16,
        2,
        reg_max,
        nc,
        iou,
        &mut Init::new(rng),
    )
    .unwrap()
    .with_iterative(iterative)
    .unwrap()
}

pub(super) fn small_refiner(
    layers: usize,
    reg_max: usize,
    nc: usize,
    iou: bool,
    rng: &mut Rng,
) -> SparseQueryRefiner {
    let sp = small_refiner_raw(layers, false, reg_max, nc, iou, rng);
    randomize_sparse(&sp, rng);
    sp
}

pub(super) fn small_inputs(
    b: usize,
    reg_max: usize,
    nc: usize,
    rng: &mut Rng,
) -> ([Tensor; 3], Tensor, Tensor, Tensor) {
    let p3 = Tensor::rand_uniform([b, 8, 4, 4], -0.8, 0.8, rng);
    let p4 = Tensor::rand_uniform([b, 12, 2, 2], -0.8, 0.8, rng);
    let p5 = Tensor::rand_uniform([b, 16, 1, 1], -0.8, 0.8, rng);
    let a = 21usize;
    let box_raw = Tensor::rand_uniform([b, 4 * reg_max, a], -0.6, 0.6, rng);
    let mut cls_data = vec![0.0f32; b * nc * a];
    for bi in 0..b {
        for ai in 0..a {
            let base = if ai < 16 { 1.5 + 0.04 * ai as f32 } else { -2.0 - 0.1 * (ai - 16) as f32 };
            let win = (ai + bi) % nc;
            for c in 0..nc {
                cls_data[(bi * nc + c) * a + ai] = if c == win { base } else { base - 1.2 - 0.1 * c as f32 };
            }
        }
    }
    let cls_raw = Tensor::from_vec(cls_data, [b, nc, a]).unwrap();
    let iou_raw = Tensor::rand_uniform([b, 1, a], -0.5, 0.5, rng);
    ([p3, p4, p5], box_raw, cls_raw, iou_raw)
}

pub(super) fn sample_targets_32() -> Vec<ImageTargets> {
    vec![
        ImageTargets {
            boxes: vec![Xyxy::new(4.0, 4.0, 18.0, 20.0), Xyxy::new(12.0, 10.0, 29.0, 28.0)],
            labels: vec![0, 2],
            weights: None,
        },
        ImageTargets { boxes: vec![Xyxy::new(6.0, 8.0, 24.0, 26.0)], labels: vec![1], weights: None },
    ]
}

pub(super) fn cdn_ctx<'a>(
    targets: &'a [ImageTargets],
    groups: usize,
    loss_cfg: &'a LossConfig,
    iou_loss_gain: f32,
    cdn_gain: f32,
    seed: u64,
    want_aux_layers: bool,
) -> SparseTrainContext<'a> {
    SparseTrainContext {
        want_aux_layers,
        cdn: Some(SparseCdnInput {
            targets,
            cdn_cfg: CdnConfig::with_groups(groups),
            loss_cfg,
            iou_loss_gain,
            cdn_gain,
            seed,
        }),
    }
}

pub(super) fn sq_mean_loss(box_raw: &Tensor, cls_raw: &Tensor, iou_raw: Option<&Tensor>) -> Tensor {
    let term = |t: &Tensor| t.to_dtype(DType::F32).unwrap().square().unwrap().mean_all().unwrap();
    let l = term(box_raw).add(&term(cls_raw)).unwrap();
    match iou_raw {
        Some(i) => l.add(&term(i)).unwrap(),
        None => l,
    }
}

pub(super) fn tiny_train_data(n_train: usize, n_val: usize, seed: u64) -> TrainData {
    let classes = ["circle", "square"];
    TrainData {
        train: tiny_synth_dataset(n_train, &classes, 64, seed),
        val: tiny_synth_dataset(n_val, &classes, 64, seed + 1),
        classes: classes.iter().map(|&s| s.into()).collect(),
    }
}

pub(super) fn tiny_v2_train_cfg() -> TrainConfig {
    let mut cfg = TrainConfig::for_arch("folo2-n");
    (cfg.imgsz, cfg.batch, cfg.epochs, cfg.workers, cfg.device) = (64, 2, 1, 0, "cpu".into());
    cfg.augment = folo_data::augment::AugmentConfig::none();
    cfg
}

pub(super) fn assert_leaves_nonzero(grads: &Grads, leaves: &[(&str, &Tensor)], min_abs: f32, tag: &str) {
    for &(name, t) in leaves {
        let gv = f32v(grads.get(t).unwrap_or_else(|| panic!("{tag}: missing grad on {name}")));
        assert!(
            gv.iter().all(|v| v.is_finite()) && gv.iter().any(|v| v.abs() > min_abs),
            "{tag}: zero or non-finite grad on {name}"
        );
    }
}

pub(super) fn assert_plan_replays(m: &FoloV2Model, x: &Tensor, tag: &str) -> super::super::HeadOutputV2 {
    let (p0, p1, p2) = (m.forward(x).unwrap(), m.forward(x).unwrap(), m.forward(x).unwrap());
    let bytes = |t: &Tensor| t.to_cpu_storage().unwrap().as_bytes().to_vec();
    assert_eq!(bytes(&p0.box_raw), bytes(&p1.box_raw), "{tag}: p0 vs p1 box");
    assert_eq!(bytes(&p1.box_raw), bytes(&p2.box_raw), "{tag}: p1 vs p2 box");
    assert_eq!(bytes(&p1.cls_raw), bytes(&p2.cls_raw), "{tag}: p1 vs p2 cls");
    assert!(m.plan_replays() >= 1, "{tag}: expected plan replay, refusal={:?}", m.plan_refusal());
    p0
}

pub(super) struct StopAfterEpoch(pub u32);
impl EpochHook for StopAfterEpoch {
    fn pauses(&mut self, epoch: u32) -> bool {
        epoch == self.0
    }
    fn pause(&mut self, _epoch: u32, stop: &AtomicBool) {
        stop.store(true, Ordering::Relaxed);
    }
}

#[test]
fn sparse_refine_param_budgets_and_config_validation() {
    for (scale, want_dq, want_heads) in
        [("n", 64, 2), ("s", 96, 3), ("m", 128, 4), ("l", 192, 6), ("x", 192, 6)]
    {
        let dq = default_sparse_dim(scale);
        let h = default_sparse_heads(dq);
        assert_eq!((dq, h), (want_dq, want_heads), "scale={scale}");
        assert!(dq.is_multiple_of(16) && dq.is_multiple_of(h));
    }

    for (scale, max_extra) in
        [("n", 180_000usize), ("s", 450_000), ("m", 650_000), ("l", 1_600_000), ("x", 1_600_000)]
    {
        let base_cfg = FoloV2Config::new(scale, 80).unwrap();
        let sp_cfg = base_cfg.clone().with_sparse_refine_k(300).with_sparse_refine_layers(2);
        let base = FoloV2Model::with_rng(base_cfg, &mut Rng::seed(1)).unwrap();
        let sp = FoloV2Model::with_rng(sp_cfg, &mut Rng::seed(1)).unwrap();
        let extra = param_count(&sp) - param_count(&base);
        assert!(
            extra > 0 && extra < max_extra,
            "scale={scale}: extra params {extra} not in (0, {max_extra})"
        );
    }

    for bad_k in [1, 15, 513, 1024] {
        assert!(FoloV2Config::new("n", 4).unwrap().with_sparse_refine_k(bad_k).validate().is_err());
    }
    assert!(FoloV2Config::new("n", 4).unwrap().with_sparse_refine_layers(1).validate().is_err());
    assert!(
        FoloV2Config::new("n", 4)
            .unwrap()
            .with_sparse_refine_k(32)
            .with_sparse_refine_layers(5)
            .validate()
            .is_err()
    );
    assert!(
        FoloV2Config::new("n", 4)
            .unwrap()
            .with_sparse_refine_k(32)
            .with_sparse_refine_layers(0)
            .validate()
            .is_ok()
    );

    let default_cfg = FoloV2Config::new("n", 80).unwrap();
    let default_json = serde_json::to_string(&default_cfg).unwrap();
    assert!(!default_json.contains("sparse_refine_k") && !default_json.contains("sparse_refine_layers"));
    let mc = default_cfg.to_model_config().unwrap();
    let mc_json = serde_json::to_string(&mc).unwrap();
    assert!(!mc_json.contains("sparse_refine_k") && !mc_json.contains("sparse_refine_layers"));

    // TrainConfig rejects v2_sparse_refine_* on v1 models and out-of-range values on v2 models.
    let mut v1_tc = TrainConfig::for_arch("folo-n");
    v1_tc.v2_sparse_refine_k = Some(300);
    assert!(v1_tc.validate().is_err());
    let mut v2_bad = TrainConfig::for_arch("folo2-n");
    v2_bad.v2_sparse_refine_k = Some(8);
    assert!(v2_bad.validate().is_err());
    v2_bad.v2_sparse_refine_k = Some(300);
    v2_bad.v2_sparse_refine_layers = Some(5);
    assert!(v2_bad.validate().is_err());
    v2_bad.v2_sparse_refine_layers = Some(2);
    assert!(v2_bad.validate().is_ok());
}

#[test]
fn sparse_refine_step0_exact_identity_cpu_and_gpu() {
    let x = Tensor::rand_uniform([2, 3, 64, 64], 0.0, 1.0, &mut Rng::seed(77));
    for (mode, iou_head, fdr_loops) in [
        (HeadMode::O2m, false, 0),
        (HeadMode::O2m, true, 0),
        (HeadMode::O2o, true, 0),
        (HeadMode::O2m, true, 1),
    ] {
        let base_cfg = FoloV2Config::new("n", 4)
            .unwrap()
            .with_head(mode)
            .with_iou_head(iou_head)
            .with_fdr_loops(fdr_loops);
        let sp_cfg = base_cfg.clone().with_sparse_refine_k(300).with_sparse_refine_layers(2);
        let base = FoloV2Model::with_rng(base_cfg, &mut Rng::seed(19)).unwrap();
        let sp = FoloV2Model::with_rng(sp_cfg, &mut Rng::seed(19)).unwrap();
        assert!(!sp.candidates_first_applies(Device::Cpu, &NmsConfig::default()));

        // All base named tensors stay bit-identical when sparse_refine_k is enabled on the same seed.
        let sp_map: HashMap<String, Tensor> =
            sp.named_tensors().into_iter().map(|nt| (nt.name, nt.tensor)).collect();
        for nt in base.named_tensors() {
            assert_eq!(f32v(&nt.tensor), f32v(&sp_map[&nt.name]), "base tensor {}", nt.name);
        }

        // Training mode step-0 identity + aux_box_raw pre-refinement tap.
        let (out_b_tr, out_s_tr) = (base.forward(&x).unwrap(), sp.forward(&x).unwrap());
        assert_eq!(f32v(&out_b_tr.box_raw), f32v(&out_s_tr.box_raw), "train box_raw {mode:?}");
        assert_eq!(f32v(&out_b_tr.cls_raw), f32v(&out_s_tr.cls_raw), "train cls_raw {mode:?}");
        assert_eq!(out_s_tr.aux_box_raw.len(), fdr_loops + 1);
        assert_eq!(f32v(out_s_tr.aux_box_raw.last().unwrap()), f32v(&out_b_tr.box_raw));
        if iou_head {
            assert_eq!(f32v(out_b_tr.iou_raw.as_ref().unwrap()), f32v(out_s_tr.iou_raw.as_ref().unwrap()));
        }
        if mode == HeadMode::O2o {
            let (bo, co) = out_b_tr.o2o.as_ref().unwrap();
            let (so, sco) = out_s_tr.o2o.as_ref().unwrap();
            assert_eq!(f32v(bo), f32v(so));
            assert_eq!(f32v(co), f32v(sco));
        }

        // Eval mode step-0 identity (empty aux_box_raw).
        base.eval();
        sp.eval();
        let _g = no_grad();
        let (out_b_ev, out_s_ev) = (base.forward(&x).unwrap(), sp.forward(&x).unwrap());
        assert!(out_s_ev.aux_box_raw.is_empty());
        assert_eq!(f32v(&out_b_ev.box_raw), f32v(&out_s_ev.box_raw), "eval box_raw {mode:?}");
        assert_eq!(f32v(&out_b_ev.cls_raw), f32v(&out_s_ev.cls_raw), "eval cls_raw {mode:?}");
        if iou_head {
            assert_eq!(f32v(out_b_ev.iou_raw.as_ref().unwrap()), f32v(out_s_ev.iou_raw.as_ref().unwrap()));
        }
    }

    // GPU step-0 exact identity (F32 + F16 when supported).
    let Some((dev, ctx)) = hardware_gpu() else { return };
    let base_cfg = FoloV2Config::new("n", 4).unwrap().with_iou_head(true);
    let sp_cfg = base_cfg.clone().with_sparse_refine_k(32).with_sparse_refine_layers(2);
    let mut base = FoloV2Model::with_rng(base_cfg, &mut Rng::seed(29)).unwrap().fused_eval_clone().unwrap();
    let mut sp = FoloV2Model::with_rng(sp_cfg, &mut Rng::seed(29)).unwrap().fused_eval_clone().unwrap();
    base.to_device(dev).unwrap();
    sp.to_device(dev).unwrap();
    let x_gpu = x.to_device(dev).unwrap();
    {
        let _g = no_grad();
        let (ob, os) = (base.forward(&x_gpu).unwrap(), sp.forward(&x_gpu).unwrap());
        assert_eq!(f32v(&ob.box_raw), f32v(&os.box_raw), "gpu f32 step-0 box_raw");
        assert_eq!(f32v(&ob.cls_raw), f32v(&os.cls_raw), "gpu f32 step-0 cls_raw");
        assert_eq!(
            f32v(ob.iou_raw.as_ref().unwrap()),
            f32v(os.iou_raw.as_ref().unwrap()),
            "gpu f32 step-0 iou_raw"
        );
    }
    if ctx.caps().shader_f16 {
        base.to_dtype(DType::F16).unwrap();
        sp.to_dtype(DType::F16).unwrap();
        let x16 = x_gpu.to_dtype(DType::F16).unwrap();
        let _g = no_grad();
        let (ob, os) = (base.forward(&x16).unwrap(), sp.forward(&x16).unwrap());
        assert_eq!((os.box_raw.dtype(), os.cls_raw.dtype()), (DType::F16, DType::F16));
        assert_eq!(f32v(&ob.box_raw), f32v(&os.box_raw), "gpu f16 step-0 box_raw");
        assert_eq!(f32v(&ob.cls_raw), f32v(&os.cls_raw), "gpu f16 step-0 cls_raw");
        assert_eq!(
            f32v(ob.iou_raw.as_ref().unwrap()),
            f32v(os.iou_raw.as_ref().unwrap()),
            "gpu f16 step-0 iou_raw"
        );
    }
}

#[test]
fn sparse_refine_grad_check_all_paths() {
    let mut rng = Rng::seed(314);
    let sp = small_refiner(2, 4, 3, true, &mut rng);

    let p3 = Tensor::rand_uniform([1, 8, 4, 4], -0.8, 0.8, &mut rng);
    let p4 = Tensor::rand_uniform([1, 12, 2, 2], -0.8, 0.8, &mut rng);
    let p5 = Tensor::rand_uniform([1, 16, 1, 1], -0.8, 0.8, &mut rng);
    let box_raw = Tensor::rand_uniform([1, 16, 21], -0.6, 0.6, &mut rng);
    // Construct cls_raw with a clear margin between top-16 and bottom-5 anchors (and distinct per-class scores)
    // so finite-difference eps perturbations keep both max-class and top-K indices strictly fixed.
    let mut cls_data = vec![0.0f32; 3 * 21];
    for a in 0..21 {
        let base = if a < 16 { 1.5 + 0.05 * a as f32 } else { -2.0 - 0.1 * (a - 16) as f32 };
        let win = a % 3;
        for c in 0..3 {
            cls_data[c * 21 + a] = if c == win { base } else { base - 1.2 - 0.1 * c as f32 };
        }
    }
    let cls_raw = Tensor::from_vec(cls_data, [1, 3, 21]).unwrap();
    let iou_raw = Tensor::rand_uniform([1, 1, 21], -0.5, 0.5, &mut rng);

    // Verify top-K sparsity: anchors 16..21 must remain completely untouched by scatter_add.
    {
        let _g = no_grad();
        let (br, cr, ir) = sp.refine([&p3, &p4, &p5], &box_raw, &cls_raw, Some(&iou_raw), 32, 32).unwrap();
        let (b0, b1) = (f32v(&box_raw), f32v(&br));
        let (c0, c1) = (f32v(&cls_raw), f32v(&cr));
        let (i0, i1) = (f32v(&iou_raw), f32v(ir.as_ref().unwrap()));
        let mut modified_top = false;
        for a in 0..16 {
            if (b0[a] - b1[a]).abs() > 1e-6 || (c0[a] - c1[a]).abs() > 1e-6 || (i0[a] - i1[a]).abs() > 1e-6 {
                modified_top = true;
            }
        }
        assert!(modified_top, "expected top-16 anchors to receive non-zero refinement");
        for a in 16..21 {
            for ch in 0..16 {
                assert_eq!(b0[ch * 21 + a], b1[ch * 21 + a], "non-topk box anchor {a}");
            }
            for ch in 0..3 {
                assert_eq!(c0[ch * 21 + a], c1[ch * 21 + a], "non-topk cls anchor {a}");
            }
            assert_eq!(i0[a], i1[a], "non-topk iou anchor {a}");
        }
    }

    let wb = Tensor::randn([1, 16, 21], 0.0, 0.3, &mut rng);
    let wc = Tensor::randn([1, 3, 21], 0.0, 0.3, &mut rng);
    let wi = Tensor::randn([1, 1, 21], 0.0, 0.3, &mut rng);
    let inputs = vec![p3, p4, p5, box_raw, cls_raw, iou_raw];

    grad_check_with(
        |v| {
            let (br, cr, ir) = sp
                .refine([&v[0], &v[1], &v[2]], &v[3], &v[4], Some(&v[5]), 32, 32)
                .map_err(|e| folo_core::Error::Autograd(e.to_string()))?;
            let lb = br.mul(&wb)?.mean_all()?;
            let lc = cr.mul(&wc)?.mean_all()?;
            let li = ir.unwrap().mul(&wi)?.mean_all()?;
            lb.add(&lc)?.add(&li)
        },
        &inputs,
        &GradCheck { eps: 5e-3, atol: 3e-3, rtol: 2.5e-2, max_checks: 36, seed: 42 },
    )
    .unwrap();

    // Every input tensor and every refiner parameter must receive finite non-zero gradients.
    let leaves: Vec<Tensor> = inputs.iter().map(|t| t.detach().requires_grad_()).collect();
    let (br, cr, ir) = sp
        .refine([&leaves[0], &leaves[1], &leaves[2]], &leaves[3], &leaves[4], Some(&leaves[5]), 32, 32)
        .unwrap();
    let loss = br
        .mul(&wb)
        .unwrap()
        .mean_all()
        .unwrap()
        .add(&cr.mul(&wc).unwrap().mean_all().unwrap())
        .unwrap()
        .add(&ir.unwrap().mul(&wi).unwrap().mean_all().unwrap())
        .unwrap();
    let grads = loss.backward().unwrap();
    assert_all_params_finite_nonzero(&sp, &grads, 1e-8);
    for (i, l) in leaves.iter().enumerate() {
        let gv = f32v(grads.get(l).expect("input grad"));
        assert!(
            gv.iter().all(|v| v.is_finite()) && gv.iter().any(|v| v.abs() > 1e-8),
            "input {i} grad zero or non-finite"
        );
    }

    // End-to-end full FoloV2Model backward into backbone, neck, dense head, and every head.sparse.* param.
    let cfg = FoloV2Config::new("n", 3)
        .unwrap()
        .with_iou_head(true)
        .with_sparse_refine_k(32)
        .with_sparse_refine_layers(1);
    let m = FoloV2Model::with_rng(cfg, &mut Rng::seed(88)).unwrap();
    randomize_sparse(m.head.sparse.as_ref().unwrap(), &mut rng);
    let img = Tensor::rand_uniform([1, 3, 64, 64], 0.0, 1.0, &mut rng);
    let out = m.forward(&img).unwrap();
    let g_full = sq_mean_loss(&out.box_raw, &out.cls_raw, out.iou_raw.as_ref()).backward().unwrap();
    assert_all_params_finite_nonzero(m.head.sparse.as_ref().unwrap(), &g_full, 1e-10);
    assert!(g_full.get(&m.backbone.as_cnn().unwrap().stem.conv.conv.weight).is_some());
}

#[test]
fn sparse_refine_cpu_vs_gpu_parity_f32_and_amp() {
    let mut rng = Rng::seed(555);
    let cfg = FoloV2Config::new("n", 4)
        .unwrap()
        .with_iou_head(true)
        .with_sparse_refine_k(32)
        .with_sparse_refine_layers(2);
    let cpu = FoloV2Model::with_rng(cfg.clone(), &mut Rng::seed(99)).unwrap();
    randomize_sparse(cpu.head.sparse.as_ref().unwrap(), &mut rng);
    let x_cpu = Tensor::rand_uniform([2, 3, 64, 64], 0.0, 1.0, &mut rng);

    // Standalone SparseQueryRefiner CPU F16-input fallback stays finite without DTypeMismatch.
    cpu.eval();
    {
        let _g = no_grad();
        let pyr = cpu.forward_features(&x_cpu).unwrap();
        let (bx, cx, ix) = cpu.head.forward([&pyr[0], &pyr[1], &pyr[2]]).unwrap();
        let sp = cpu.head.sparse.as_ref().unwrap();
        let p_f16: Vec<Tensor> = pyr.iter().map(|t| t.to_dtype(DType::F16).unwrap()).collect();
        let (b16, c16, i16) = (
            bx.to_dtype(DType::F16).unwrap(),
            cx.to_dtype(DType::F16).unwrap(),
            ix.as_ref().unwrap().to_dtype(DType::F16).unwrap(),
        );
        let (rb, rc, ri) =
            sp.refine([&p_f16[0], &p_f16[1], &p_f16[2]], &b16, &c16, Some(&i16), 64, 64).unwrap();
        assert_eq!(
            (rb.dtype(), rc.dtype(), ri.as_ref().unwrap().dtype()),
            (DType::F16, DType::F16, DType::F16)
        );
        assert!(f32v(&rb).iter().chain(&f32v(&rc)).all(|v| v.is_finite()));
    }

    let Some((dev, ctx)) = hardware_gpu() else { return };
    let mut gpu = cpu.fused_eval_clone().unwrap();
    let cpu_fused = cpu.fused_eval_clone().unwrap();
    gpu.to_device(dev).unwrap();
    let x_gpu = x_cpu.to_device(dev).unwrap();

    // Eval CPU vs GPU F32 parity + ForwardPlans replay.
    {
        let _g = no_grad();
        let oc = cpu_fused.forward(&x_cpu).unwrap();
        let og = gpu.forward(&x_gpu).unwrap();
        assert_tensors_close(&og.box_raw, &oc.box_raw, 2e-3, "gpu f32 box_raw");
        assert_tensors_close(&og.cls_raw, &oc.cls_raw, 2e-3, "gpu f32 cls_raw");
        assert_tensors_close(
            og.iou_raw.as_ref().unwrap(),
            oc.iou_raw.as_ref().unwrap(),
            2e-3,
            "gpu f32 iou_raw",
        );

        gpu.set_forward_plans(true);
        assert_plan_replays(&gpu, &x_gpu, "gpu f32");
    }

    // Training-mode forward + backward GPU F32 & F16 AMP parity.
    let mut gpu_tr = FoloV2Model::with_rng(cfg, &mut Rng::seed(99)).unwrap();
    crate::test_util::copy_matching_state(&cpu, &gpu_tr);
    gpu_tr.to_device(dev).unwrap();
    cpu.train();
    gpu_tr.train();
    let oc = cpu.forward(&x_cpu).unwrap();
    let og = gpu_tr.forward(&x_gpu).unwrap();
    assert_tensors_close(&og.box_raw, &oc.box_raw, 3e-3, "gpu train f32 box_raw");
    assert_tensors_close(&og.cls_raw, &oc.cls_raw, 3e-3, "gpu train f32 cls_raw");
    let g_gpu = sq_mean_loss(&og.box_raw, &og.cls_raw, og.iou_raw.as_ref()).backward().unwrap();
    assert_all_params_finite_nonzero(gpu_tr.head.sparse.as_ref().unwrap(), &g_gpu, 1e-10);

    if ctx.caps().shader_f16 {
        // Standalone SparseQueryRefiner GPU F16 AMP vs CPU F32 numerical parity (with clean top-K margin
        // so F16 rounding in the backbone cannot flip a borderline rank-K anchor).
        let sp_cpu = cpu.head.sparse.as_ref().unwrap();
        let sp_gpu = gpu_tr.head.sparse.as_ref().unwrap();
        let pyr_c = cpu_fused.forward_features(&x_cpu).unwrap();
        let (bx_c, mut cx_c, ix_c) = cpu_fused.head.forward([&pyr_c[0], &pyr_c[1], &pyr_c[2]]).unwrap();
        let mut ramp = vec![0.0f32; 2 * 4 * 84];
        for b_i in 0..2 {
            for a_i in 0..84 {
                let boost = if a_i < 32 { 3.0 } else { -3.0 };
                ramp[(b_i * 4) * 84 + a_i] = boost;
            }
        }
        cx_c = cx_c.add(&Tensor::from_vec(ramp, [2, 4, 84]).unwrap()).unwrap();
        let (rb_c, rc_c, ri_c) =
            sp_cpu.refine([&pyr_c[0], &pyr_c[1], &pyr_c[2]], &bx_c, &cx_c, ix_c.as_ref(), 64, 64).unwrap();
        let pyr_g: Vec<Tensor> = pyr_c.iter().map(|t| t.to_device(dev).unwrap()).collect();
        let (bx_g, cx_g, ix_g) = (
            bx_c.to_device(dev).unwrap(),
            cx_c.to_device(dev).unwrap(),
            ix_c.as_ref().unwrap().to_device(dev).unwrap(),
        );
        let (rb_amp, rc_amp, ri_amp) = folo_core::with_autocast(true, || {
            sp_gpu.refine([&pyr_g[0], &pyr_g[1], &pyr_g[2]], &bx_g, &cx_g, Some(&ix_g), 64, 64)
        })
        .unwrap();
        assert_tensors_close(&rb_amp, &rb_c, 1e-2, "sparse gpu amp box_raw");
        assert_tensors_close(&rc_amp, &rc_c, 1e-2, "sparse gpu amp cls_raw");
        assert_tensors_close(
            ri_amp.as_ref().unwrap(),
            ri_c.as_ref().unwrap(),
            1e-2,
            "sparse gpu amp iou_raw",
        );

        // Full FoloV2Model GPU F16 AMP forward + backward finiteness & non-zero gradients on all sparse params.
        let og_amp = folo_core::with_autocast(true, || gpu_tr.forward(&x_gpu)).unwrap();
        assert!(f32v(&og_amp.box_raw).iter().chain(&f32v(&og_amp.cls_raw)).all(|v| v.is_finite()));
        let g_amp = folo_core::with_autocast(true, || {
            sq_mean_loss(&og_amp.box_raw, &og_amp.cls_raw, og_amp.iou_raw.as_ref()).backward()
        })
        .unwrap();
        assert_all_params_finite_nonzero(gpu_tr.head.sparse.as_ref().unwrap(), &g_amp, 1e-10);
    }
}

#[test]
fn sparse_refine_save_load_and_serde_backward_compat() {
    let tmp = TestDir::new("folo-sparse-refine-io");
    let mut rng = Rng::seed(707);
    let cfg = FoloV2Config::new("n", 4)
        .unwrap()
        .with_iou_head(true)
        .with_sparse_refine_k(32)
        .with_sparse_refine_layers(2);
    let m = FoloV2Model::with_rng(cfg.clone(), &mut Rng::seed(12)).unwrap();
    randomize_sparse(m.head.sparse.as_ref().unwrap(), &mut rng);
    m.eval();

    let path = tmp.join("sparse_v2.folo");
    m.save(&path).unwrap();
    let loaded = FoloV2Model::open(&path).unwrap();
    loaded.eval();
    assert_eq!(loaded.config().sparse_refine_k, 32);
    assert_eq!(loaded.config().sparse_refine_layers, 2);

    let x = Tensor::rand_uniform([1, 3, 64, 64], 0.0, 1.0, &mut rng);
    let _g = no_grad();
    let (o1, o2) = (m.forward(&x).unwrap(), loaded.forward(&x).unwrap());
    assert_eq!(f32v(&o1.box_raw), f32v(&o2.box_raw));
    assert_eq!(f32v(&o1.cls_raw), f32v(&o2.cls_raw));
    assert_eq!(f32v(o1.iou_raw.as_ref().unwrap()), f32v(o2.iou_raw.as_ref().unwrap()));

    // Legacy ModelConfig JSON without sparse_refine_* fields deserializes cleanly to 0, 0.
    let legacy_mc = ModelConfig::new_v2("n", 4).unwrap();
    let legacy_json = serde_json::to_string(&legacy_mc).unwrap();
    assert!(!legacy_json.contains("sparse_refine_k") && !legacy_json.contains("sparse_refine_layers"));
    let back_mc: ModelConfig = serde_json::from_str(&legacy_json).unwrap();
    let back_v2 = FoloV2Config::from_model_config(&back_mc).unwrap();
    assert_eq!((back_v2.sparse_refine_k, back_v2.sparse_refine_layers), (0, 0));

    // ONNX export reports clear Unsupported error rather than silently dropping head.sparse.*.
    let fused = m.fused_eval_clone().unwrap();
    assert!(fused.to_onnx(&crate::export::onnx::OnnxOptions::new(64)).is_err());
}

#[test]
fn sparse_refine_trainer_smoke_two_steps() {
    let tmp = TestDir::new("folo-sparse-refine-train");
    let mut cfg = tiny_v2_train_cfg();
    cfg.seed = 11;
    cfg.v2_iou_head = Some(true);
    cfg.v2_sparse_refine_k = Some(32);
    cfg.v2_sparse_refine_layers = Some(1);
    cfg.loss.golsd_weight = 0.25;

    let mut trainer = Trainer::new(
        cfg,
        tiny_train_data(4, 2, 33),
        TrainOptions { run_dir: Some(tmp.path().to_path_buf()), ..TrainOptions::default() },
    )
    .unwrap();
    let report = trainer.run().unwrap();
    assert_eq!(report.epochs_completed, 1);

    let last = tmp.join("weights/last.folo");
    let loaded = FoloV2Model::open(&last).unwrap();
    assert_eq!(loaded.config().sparse_refine_k, 32);
    assert_eq!(loaded.config().sparse_refine_layers, 1);
    let sp = loaded.head.sparse.as_ref().expect("sparse refiner saved");
    // Step 1 updates delta_box/delta_cls weights from 0, confirming gradients flowed during Trainer::run.
    let db = f32v(&sp.delta_box.weight);
    let dc = f32v(&sp.delta_cls.weight);
    assert!(db.iter().all(|v| v.is_finite()) && dc.iter().all(|v| v.is_finite()));
    assert!(
        db.iter().any(|v| v.abs() > 1e-8) || dc.iter().any(|v| v.abs() > 1e-8),
        "expected sparse refiner output heads to update during 2-step training"
    );
}
