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

pub(super) fn sparse_v2_cfg(scale: &str, nc: usize, k: usize, layers: usize) -> FoloV2Config {
    FoloV2Config::new(scale, nc).unwrap().with_sparse_refine_k(k).with_sparse_refine_layers(layers)
}

pub(super) fn leaf(t: &Tensor) -> Tensor {
    t.detach().requires_grad_()
}

pub(super) fn leaf_on(t: &Tensor, dev: Device, grad: bool) -> Tensor {
    let x = if t.device() == dev { t.detach() } else { t.to_device(dev).unwrap().detach() };
    if grad { x.requires_grad_() } else { x }
}

pub(super) fn bits_of(t: &Tensor) -> Vec<u32> {
    f32v(t).into_iter().map(f32::to_bits).collect()
}

pub(super) fn v2_model(cfg: FoloV2Config, seed: u64) -> FoloV2Model {
    FoloV2Model::with_rng(cfg, &mut Rng::seed(seed)).unwrap()
}

pub(super) fn sparse_of(m: &FoloV2Model) -> &SparseQueryRefiner {
    m.head.sparse.as_ref().unwrap()
}

pub(super) fn weighted_triple(
    b: &Tensor,
    c: &Tensor,
    i: &Tensor,
    wb: &Tensor,
    wc: &Tensor,
    wi: &Tensor,
) -> folo_core::Result<Tensor> {
    b.mul(wb)?.mean_all()?.add(&c.mul(wc)?.mean_all()?)?.add(&i.mul(wi)?.mean_all()?)
}

#[track_caller]
pub(super) fn assert_close_triple(
    got: (&Tensor, &Tensor, Option<&Tensor>),
    want: (&Tensor, &Tensor, Option<&Tensor>),
    tol: f32,
    tag: &str,
) {
    assert_tensors_close(got.0, want.0, tol, &format!("{tag} box"));
    assert_tensors_close(got.1, want.1, tol, &format!("{tag} cls"));
    if let (Some(gi), Some(wi)) = (got.2, want.2) {
        assert_tensors_close(gi, wi, tol, &format!("{tag} iou"));
    }
}

#[track_caller]
pub(super) fn assert_grads_close(
    got: &Grads,
    want: &Grads,
    pairs: &[(&str, &Tensor, &Tensor)],
    tol: f32,
    tag: &str,
) {
    for &(name, gt, wt) in pairs {
        assert_tensors_close(
            got.get(gt).unwrap_or_else(|| panic!("{tag}: missing got grad for {name}")),
            want.get(wt).unwrap_or_else(|| panic!("{tag}: missing want grad for {name}")),
            tol,
            &format!("{tag} {name}"),
        );
    }
}

#[track_caller]
pub(super) fn assert_module_grads_close(
    gm: &dyn Module,
    gg: &Grads,
    wm: &dyn Module,
    wg: &Grads,
    tol: f32,
    tag: &str,
) {
    for ((name, gp), (_, wp)) in gm.named_parameters().into_iter().zip(wm.named_parameters()) {
        assert_tensors_close(
            gg.get(&gp).unwrap_or_else(|| panic!("{tag}: missing got grad for {name}")),
            wg.get(&wp).unwrap_or_else(|| panic!("{tag}: missing want grad for {name}")),
            tol,
            &format!("{tag} {name}"),
        );
    }
}

pub(super) fn fp_of_tc(
    tc: &TrainConfig,
    nc: usize,
    n_train: usize,
    mc: Option<ModelConfig>,
) -> crate::train::MemoryFootprint {
    let mut req =
        crate::train::AutoBatchRequest::from_train_config(tc, nc, n_train, None, None, None).unwrap();
    if let Some(mc) = mc {
        req = req.with_model_config(mc);
    }
    crate::train::estimate_training_footprint(&req).unwrap()
}

pub(super) fn mk_layer_pair(
    d_q: usize,
    heads: usize,
    seed: u64,
    dev: Device,
    f16: bool,
) -> (SparseRefineLayer, SparseRefineLayer) {
    let mut rng = Rng::seed(seed);
    let mut a = SparseRefineLayer::new(d_q, heads, &mut Init::new(&mut rng)).unwrap();
    {
        let _g = no_grad();
        copy_uniform(&a.gamma1, -0.25, 0.25, &mut rng);
        copy_uniform(&a.gamma2, -0.25, 0.25, &mut rng);
    }
    let mut b = SparseRefineLayer::new(d_q, heads, &mut Init::new(&mut Rng::seed(seed + 1))).unwrap();
    crate::test_util::copy_matching_state(&a, &b);
    if f16 {
        for m in [&mut a, &mut b] {
            m.to_dtype(DType::F16).unwrap();
            m.to_device(dev).unwrap();
        }
    } else {
        b.to_device(dev).unwrap();
    }
    (a, b)
}

pub(super) fn rand_xyxy(b: usize, n: usize, degenerate_stride: usize, rng: &mut Rng) -> Tensor {
    let mut out = Vec::with_capacity(b * n * 4);
    for idx in 0..b * n {
        let x1 = rng.uniform(0.0, 200.0);
        let y1 = rng.uniform(0.0, 200.0);
        let (dx, dy) = if degenerate_stride > 0 && idx % degenerate_stride == 0 {
            (0.0, 0.0)
        } else {
            (rng.uniform(4.0, 120.0), rng.uniform(4.0, 120.0))
        };
        out.extend_from_slice(&[x1, y1, x1 + dx, y1 + dy]);
    }
    Tensor::from_vec(out, [b, n, 4]).unwrap()
}

pub(super) fn save_v2(
    dir: &TestDir,
    name: &str,
    cfg: FoloV2Config,
    classes: &[&str],
    seed: u64,
) -> std::path::PathBuf {
    let mut m = FoloV2Model::with_rng(cfg, &mut Rng::seed(seed)).unwrap();
    m.set_classes(classes.iter().map(|&s| s.into()).collect()).unwrap();
    let path = dir.join(name);
    m.save(&path).unwrap();
    path
}

#[track_caller]
pub(super) fn assert_head_eq(
    a: &super::super::HeadOutputV2,
    b: &super::super::HeadOutputV2,
    expect_iou: bool,
    expect_o2o: bool,
    tag: &str,
) {
    assert_eq!(f32v(&a.box_raw), f32v(&b.box_raw), "{tag} box_raw");
    assert_eq!(f32v(&a.cls_raw), f32v(&b.cls_raw), "{tag} cls_raw");
    assert_eq!((a.iou_raw.is_some(), b.iou_raw.is_some()), (expect_iou, expect_iou), "{tag} iou presence");
    if expect_iou {
        assert_eq!(f32v(a.iou_raw.as_ref().unwrap()), f32v(b.iou_raw.as_ref().unwrap()), "{tag} iou_raw");
    }
    assert_eq!((a.o2o.is_some(), b.o2o.is_some()), (expect_o2o, expect_o2o), "{tag} o2o presence");
    if expect_o2o {
        let (ab, ac) = a.o2o.as_ref().unwrap();
        let (bb, bc) = b.o2o.as_ref().unwrap();
        assert_eq!((f32v(ab), f32v(ac)), (f32v(bb), f32v(bc)), "{tag} o2o");
    }
}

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

pub(super) fn cdn_input<'a>(
    targets: &'a [ImageTargets],
    groups: usize,
    loss_cfg: &'a LossConfig,
    iou_loss_gain: f32,
    cdn_gain: f32,
    seed: u64,
) -> SparseCdnInput<'a> {
    SparseCdnInput {
        targets,
        cdn_cfg: CdnConfig::with_groups(groups),
        loss_cfg,
        iou_loss_gain,
        cdn_gain,
        seed,
    }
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
        cdn: Some(cdn_input(targets, groups, loss_cfg, iou_loss_gain, cdn_gain, seed)),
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
        let extra = param_count(&v2_model(sp_cfg, 1)) - param_count(&v2_model(base_cfg, 1));
        assert!(extra > 0 && extra < max_extra, "scale={scale}: extra={extra} max={max_extra}");
    }

    for bad_k in [1, 15, 513, 1024] {
        assert!(FoloV2Config::new("n", 4).unwrap().with_sparse_refine_k(bad_k).validate().is_err());
    }
    assert!(FoloV2Config::new("n", 4).unwrap().with_sparse_refine_layers(1).validate().is_err());
    assert!(sparse_v2_cfg("n", 4, 32, 5).validate().is_err());
    assert!(sparse_v2_cfg("n", 4, 32, 0).validate().is_ok());

    let default_cfg = FoloV2Config::new("n", 80).unwrap();
    for json in [
        serde_json::to_string(&default_cfg).unwrap(),
        serde_json::to_string(&default_cfg.to_model_config().unwrap()).unwrap(),
    ] {
        assert!(!json.contains("sparse_refine_k") && !json.contains("sparse_refine_layers"));
    }

    let v2 = TrainConfig::for_arch("folo2-n");
    for bad in [
        TrainConfig { v2_sparse_refine_k: Some(300), ..TrainConfig::for_arch("folo-n") },
        TrainConfig { v2_sparse_refine_k: Some(8), ..v2.clone() },
        TrainConfig { v2_sparse_refine_k: Some(300), v2_sparse_refine_layers: Some(5), ..v2.clone() },
    ] {
        assert!(bad.validate().is_err());
    }
    TrainConfig { v2_sparse_refine_k: Some(300), v2_sparse_refine_layers: Some(2), ..v2 }.validate().unwrap();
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
        let (base, sp) = (v2_model(base_cfg, 19), v2_model(sp_cfg, 19));
        assert!(!sp.candidates_first_applies(Device::Cpu, &NmsConfig::default()));

        let sp_map: HashMap<String, Tensor> =
            sp.named_tensors().into_iter().map(|nt| (nt.name, nt.tensor)).collect();
        for nt in base.named_tensors() {
            assert_eq!(f32v(&nt.tensor), f32v(&sp_map[&nt.name]), "base tensor {}", nt.name);
        }

        let (out_b_tr, out_s_tr) = (base.forward(&x).unwrap(), sp.forward(&x).unwrap());
        assert_head_eq(&out_b_tr, &out_s_tr, iou_head, mode == HeadMode::O2o, &format!("train {mode:?}"));
        assert_eq!(out_s_tr.aux_box_raw.len(), fdr_loops + 1);
        assert_eq!(f32v(out_s_tr.aux_box_raw.last().unwrap()), f32v(&out_b_tr.box_raw));

        base.eval();
        sp.eval();
        let _g = no_grad();
        let (out_b_ev, out_s_ev) = (base.forward(&x).unwrap(), sp.forward(&x).unwrap());
        assert!(out_s_ev.aux_box_raw.is_empty());
        assert_head_eq(&out_b_ev, &out_s_ev, iou_head, false, &format!("eval {mode:?}"));
    }

    let Some((dev, ctx)) = hardware_gpu() else { return };
    let base_cfg = FoloV2Config::new("n", 4).unwrap().with_iou_head(true);
    let sp_cfg = base_cfg.clone().with_sparse_refine_k(32).with_sparse_refine_layers(2);
    let (mut base, mut sp) = (
        v2_model(base_cfg, 29).fused_eval_clone().unwrap(),
        v2_model(sp_cfg, 29).fused_eval_clone().unwrap(),
    );
    base.to_device(dev).unwrap();
    sp.to_device(dev).unwrap();
    let x_gpu = x.to_device(dev).unwrap();
    let dtypes: &[DType] = if ctx.caps().shader_f16 { &[DType::F32, DType::F16] } else { &[DType::F32] };
    for &dt in dtypes {
        if dt == DType::F16 {
            base.to_dtype(DType::F16).unwrap();
            sp.to_dtype(DType::F16).unwrap();
        }
        let xi = if dt == DType::F16 { x_gpu.to_dtype(DType::F16).unwrap() } else { x_gpu.clone() };
        let _g = no_grad();
        let (ob, os) = (base.forward(&xi).unwrap(), sp.forward(&xi).unwrap());
        assert_eq!((os.box_raw.dtype(), os.cls_raw.dtype()), (dt, dt));
        assert_head_eq(&ob, &os, true, false, &format!("gpu {dt:?} step-0"));
    }
}

#[test]
fn sparse_refine_grad_check_all_paths() {
    let mut rng = Rng::seed(314);
    let sp = small_refiner(2, 4, 3, true, &mut rng);
    let ([p3, p4, p5], box_raw, cls_raw, iou_raw) = small_inputs(1, 4, 3, &mut rng);

    {
        let _g = no_grad();
        let (br, cr, ir) = sp.refine([&p3, &p4, &p5], &box_raw, &cls_raw, Some(&iou_raw), 32, 32).unwrap();
        let ((b0, b1), (c0, c1), (i0, i1)) = (
            (f32v(&box_raw), f32v(&br)),
            (f32v(&cls_raw), f32v(&cr)),
            (f32v(&iou_raw), f32v(ir.as_ref().unwrap())),
        );
        assert!((0..16).any(|a| (b0[a] - b1[a]).abs() > 1e-6
            || (c0[a] - c1[a]).abs() > 1e-6
            || (i0[a] - i1[a]).abs() > 1e-6));
        for a in 16..21 {
            assert!((0..16).all(|ch| b0[ch * 21 + a] == b1[ch * 21 + a]));
            assert!((0..3).all(|ch| c0[ch * 21 + a] == c1[ch * 21 + a]));
            assert_eq!(i0[a], i1[a]);
        }
    }

    let (wb, wc, wi) = (
        Tensor::randn([1, 16, 21], 0.0, 0.3, &mut rng),
        Tensor::randn([1, 3, 21], 0.0, 0.3, &mut rng),
        Tensor::randn([1, 1, 21], 0.0, 0.3, &mut rng),
    );
    let inputs = vec![p3, p4, p5, box_raw, cls_raw, iou_raw];

    grad_check_with(
        |v| {
            let (br, cr, ir) = sp
                .refine([&v[0], &v[1], &v[2]], &v[3], &v[4], Some(&v[5]), 32, 32)
                .map_err(|e| folo_core::Error::Autograd(e.to_string()))?;
            weighted_triple(&br, &cr, ir.as_ref().unwrap(), &wb, &wc, &wi)
        },
        &inputs,
        &GradCheck { eps: 5e-3, atol: 3e-3, rtol: 2.5e-2, max_checks: 36, seed: 42 },
    )
    .unwrap();

    let leaves: Vec<Tensor> = inputs.iter().map(leaf).collect();
    let (br, cr, ir) = sp
        .refine([&leaves[0], &leaves[1], &leaves[2]], &leaves[3], &leaves[4], Some(&leaves[5]), 32, 32)
        .unwrap();
    let grads = weighted_triple(&br, &cr, ir.as_ref().unwrap(), &wb, &wc, &wi).unwrap().backward().unwrap();
    assert_all_params_finite_nonzero(&sp, &grads, 1e-8);
    let named_leaves: Vec<_> = ["p3", "p4", "p5", "box", "cls", "iou"].into_iter().zip(&leaves).collect();
    assert_leaves_nonzero(&grads, &named_leaves, 1e-8, "grad_check");

    let m = v2_model(sparse_v2_cfg("n", 3, 32, 1).with_iou_head(true), 88);
    randomize_sparse(sparse_of(&m), &mut rng);
    let img = Tensor::rand_uniform([1, 3, 64, 64], 0.0, 1.0, &mut rng);
    let out = m.forward(&img).unwrap();
    let g_full = sq_mean_loss(&out.box_raw, &out.cls_raw, out.iou_raw.as_ref()).backward().unwrap();
    assert_all_params_finite_nonzero(sparse_of(&m), &g_full, 1e-10);
    assert!(g_full.get(&m.backbone.as_cnn().unwrap().stem.conv.conv.weight).is_some());
}

#[test]
fn sparse_refine_cpu_vs_gpu_parity_f32_and_amp() {
    let mut rng = Rng::seed(555);
    let cfg = sparse_v2_cfg("n", 4, 32, 2).with_iou_head(true);
    let cpu = v2_model(cfg.clone(), 99);
    randomize_sparse(sparse_of(&cpu), &mut rng);
    let x_cpu = Tensor::rand_uniform([2, 3, 64, 64], 0.0, 1.0, &mut rng);

    cpu.eval();
    {
        let _g = no_grad();
        let pyr = cpu.forward_features(&x_cpu).unwrap();
        let (bx, cx, ix) = cpu.head.forward(pyr.each_ref()).unwrap();
        let p_f16 = pyr.each_ref().map(|t| t.to_dtype(DType::F16).unwrap());
        let (b16, c16, i16) = (
            bx.to_dtype(DType::F16).unwrap(),
            cx.to_dtype(DType::F16).unwrap(),
            ix.as_ref().unwrap().to_dtype(DType::F16).unwrap(),
        );
        let (rb, rc, ri) = sparse_of(&cpu).refine(p_f16.each_ref(), &b16, &c16, Some(&i16), 64, 64).unwrap();
        assert_eq!(
            (rb.dtype(), rc.dtype(), ri.as_ref().unwrap().dtype()),
            (DType::F16, DType::F16, DType::F16)
        );
        assert!(f32v(&rb).iter().chain(&f32v(&rc)).all(|v| v.is_finite()));
    }

    let Some((dev, ctx)) = hardware_gpu() else { return };
    let (mut gpu, cpu_fused) = (cpu.fused_eval_clone().unwrap(), cpu.fused_eval_clone().unwrap());
    gpu.to_device(dev).unwrap();
    let x_gpu = x_cpu.to_device(dev).unwrap();

    {
        let _g = no_grad();
        let (oc, og) = (cpu_fused.forward(&x_cpu).unwrap(), gpu.forward(&x_gpu).unwrap());
        assert_close_triple(
            (&og.box_raw, &og.cls_raw, og.iou_raw.as_ref()),
            (&oc.box_raw, &oc.cls_raw, oc.iou_raw.as_ref()),
            2e-3,
            "gpu f32",
        );
        gpu.set_forward_plans(true);
        assert_plan_replays(&gpu, &x_gpu, "gpu f32");
    }

    let mut gpu_tr = v2_model(cfg, 99);
    crate::test_util::copy_matching_state(&cpu, &gpu_tr);
    gpu_tr.to_device(dev).unwrap();
    cpu.train();
    gpu_tr.train();
    let (oc, og) = (cpu.forward(&x_cpu).unwrap(), gpu_tr.forward(&x_gpu).unwrap());
    assert_close_triple(
        (&og.box_raw, &og.cls_raw, None),
        (&oc.box_raw, &oc.cls_raw, None),
        3e-3,
        "gpu train f32",
    );
    let g_gpu = sq_mean_loss(&og.box_raw, &og.cls_raw, og.iou_raw.as_ref()).backward().unwrap();
    assert_all_params_finite_nonzero(sparse_of(&gpu_tr), &g_gpu, 1e-10);

    if ctx.caps().shader_f16 {
        let pyr_c = cpu_fused.forward_features(&x_cpu).unwrap();
        let (bx_c, mut cx_c, ix_c) = cpu_fused.head.forward(pyr_c.each_ref()).unwrap();
        let mut ramp = vec![0.0f32; 2 * 4 * 84];
        for b_i in 0..2 {
            for a_i in 0..84 {
                ramp[(b_i * 4) * 84 + a_i] = if a_i < 32 { 3.0 } else { -3.0 };
            }
        }
        cx_c = cx_c.add(&Tensor::from_vec(ramp, [2, 4, 84]).unwrap()).unwrap();
        let (rb_c, rc_c, ri_c) =
            sparse_of(&cpu).refine(pyr_c.each_ref(), &bx_c, &cx_c, ix_c.as_ref(), 64, 64).unwrap();
        let pyr_g = pyr_c.each_ref().map(|t| t.to_device(dev).unwrap());
        let (bx_g, cx_g, ix_g) = (
            bx_c.to_device(dev).unwrap(),
            cx_c.to_device(dev).unwrap(),
            ix_c.as_ref().unwrap().to_device(dev).unwrap(),
        );
        let (rb_amp, rc_amp, ri_amp) = folo_core::with_autocast(true, || {
            sparse_of(&gpu_tr).refine(pyr_g.each_ref(), &bx_g, &cx_g, Some(&ix_g), 64, 64)
        })
        .unwrap();
        assert_close_triple(
            (&rb_amp, &rc_amp, ri_amp.as_ref()),
            (&rb_c, &rc_c, ri_c.as_ref()),
            1e-2,
            "sparse gpu amp",
        );

        let og_amp = folo_core::with_autocast(true, || gpu_tr.forward(&x_gpu)).unwrap();
        assert!(f32v(&og_amp.box_raw).iter().chain(&f32v(&og_amp.cls_raw)).all(|v| v.is_finite()));
        let g_amp = folo_core::with_autocast(true, || {
            sq_mean_loss(&og_amp.box_raw, &og_amp.cls_raw, og_amp.iou_raw.as_ref()).backward()
        })
        .unwrap();
        assert_all_params_finite_nonzero(sparse_of(&gpu_tr), &g_amp, 1e-10);
    }
}

#[test]
fn sparse_refine_save_load_and_serde_backward_compat() {
    let tmp = TestDir::new("folo-sparse-refine-io");
    let mut rng = Rng::seed(707);
    let m = v2_model(sparse_v2_cfg("n", 4, 32, 2).with_iou_head(true), 12);
    randomize_sparse(sparse_of(&m), &mut rng);
    m.eval();

    let path = tmp.join("sparse_v2.folo");
    m.save(&path).unwrap();
    let loaded = FoloV2Model::open(&path).unwrap();
    loaded.eval();
    assert_eq!((loaded.config().sparse_refine_k, loaded.config().sparse_refine_layers), (32, 2));

    let x = Tensor::rand_uniform([1, 3, 64, 64], 0.0, 1.0, &mut rng);
    let _g = no_grad();
    assert_head_eq(&m.forward(&x).unwrap(), &loaded.forward(&x).unwrap(), true, false, "save/load");

    let legacy_json = serde_json::to_string(&ModelConfig::new_v2("n", 4).unwrap()).unwrap();
    assert!(!legacy_json.contains("sparse_refine_k") && !legacy_json.contains("sparse_refine_layers"));
    let back_v2 = FoloV2Config::from_model_config(&serde_json::from_str(&legacy_json).unwrap()).unwrap();
    assert_eq!((back_v2.sparse_refine_k, back_v2.sparse_refine_layers), (0, 0));

    let fused = m.fused_eval_clone().unwrap();
    assert!(fused.to_onnx(&crate::export::onnx::OnnxOptions::new(64)).is_err());
}

#[test]
fn sparse_refine_trainer_smoke_two_steps() {
    let tmp = TestDir::new("folo-sparse-refine-train");
    let mut cfg = tiny_v2_train_cfg();
    (cfg.seed, cfg.v2_iou_head, cfg.v2_sparse_refine_k, cfg.v2_sparse_refine_layers, cfg.loss.golsd_weight) =
        (11, Some(true), Some(32), Some(1), 0.25);

    let mut trainer = Trainer::new(
        cfg,
        tiny_train_data(4, 2, 33),
        TrainOptions { run_dir: Some(tmp.path().to_path_buf()), ..TrainOptions::default() },
    )
    .unwrap();
    assert_eq!(trainer.run().unwrap().epochs_completed, 1);

    let loaded = FoloV2Model::open(tmp.join("weights/last.folo")).unwrap();
    assert_eq!((loaded.config().sparse_refine_k, loaded.config().sparse_refine_layers), (32, 1));
    let sp = sparse_of(&loaded);
    let (db, dc) = (f32v(&sp.delta_box.weight), f32v(&sp.delta_cls.weight));
    assert!(
        db.iter().chain(&dc).all(|v| v.is_finite()) && db.iter().chain(&dc).any(|v| v.abs() > 1e-8),
        "expected finite non-zero update on sparse refiner output heads"
    );
}
