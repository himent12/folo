//! Unit and integration tests for opt-in iterative per-layer multi-scale box re-sampling
//! (`sparse_refine_iter`) in [`SparseQueryRefiner`] and its Contrastive Denoising (CDN) branch.

use folo_api::RunStatus;
use folo_core::rng::Rng;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_core::{DType, Error as CoreError, Tensor, no_grad, with_autocast};
use folo_nn::Module;
use folo_nn::io::ModelFile;
use folo_nn::optim::StandardGroups;
use folo_test_support::TestDir;

use super::*;
use crate::boxes::Xyxy;
use crate::loss::{ImageTargets, LossConfig};
use crate::model::HeadMode;
use crate::model::v2::{FoloV2Config, FoloV2Model};
use crate::test_util::{
    assert_all_params_finite_nonzero, assert_tensors_close, copy_uniform, f32v, hardware_gpu,
    randomize_linear, tiny_synth_dataset,
};
use crate::train::{
    AutoBatchRequest, TrainConfig, TrainData, TrainOptions, Trainer, estimate_training_footprint,
};

fn param_count(m: &dyn Module) -> usize {
    m.parameters().iter().map(Tensor::numel).sum()
}

fn randomize_sparse_shared(sp: &SparseQueryRefiner, rng: &mut Rng) {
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

fn randomize_iter_gammas(sp: &SparseQueryRefiner, rng: &mut Rng) {
    let _g = no_grad();
    for g in sp.iter_gammas() {
        copy_uniform(g, -0.25, 0.25, rng);
    }
}

fn assert_shared_params_identical(sp_off: &SparseQueryRefiner, sp_on: &SparseQueryRefiner) {
    let off_params = sp_off.named_parameters();
    let on_shared: Vec<_> =
        sp_on.named_parameters().into_iter().filter(|(n, _)| !n.starts_with("iter_gamma")).collect();
    assert_eq!(off_params.len(), on_shared.len());
    for ((n1, t1), (n2, t2)) in off_params.iter().zip(&on_shared) {
        assert_eq!(n1, n2);
        assert_eq!(f32v(t1), f32v(t2), "shared parameter `{n1}` must be bit-identical");
    }
}

fn small_iter_refiner(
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

fn small_inputs(b: usize, reg_max: usize, nc: usize, rng: &mut Rng) -> ([Tensor; 3], Tensor, Tensor, Tensor) {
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

fn sample_targets_32() -> Vec<ImageTargets> {
    vec![
        ImageTargets {
            boxes: vec![Xyxy::new(4.0, 4.0, 18.0, 20.0), Xyxy::new(12.0, 10.0, 29.0, 28.0)],
            labels: vec![0, 2],
            weights: None,
        },
        ImageTargets { boxes: vec![Xyxy::new(6.0, 8.0, 24.0, 26.0)], labels: vec![1], weights: None },
    ]
}

#[test]
fn sparse_refine_iter_config_validation_param_budget_groups_and_footprint() {
    // 1. Validation rules: requires sparse_refine_k in 16..=512 AND sparse_refine_layers >= 2.
    assert!(FoloV2Config::new("n", 4).unwrap().with_sparse_refine_iter(true).validate().is_err());
    assert!(
        FoloV2Config::new("n", 4)
            .unwrap()
            .with_sparse_refine_k(32)
            .with_sparse_refine_layers(0)
            .with_sparse_refine_iter(true)
            .validate()
            .is_err()
    );
    assert!(
        FoloV2Config::new("n", 4)
            .unwrap()
            .with_sparse_refine_k(32)
            .with_sparse_refine_layers(1)
            .with_sparse_refine_iter(true)
            .validate()
            .is_err()
    );
    for l in 2..=4 {
        let cfg = FoloV2Config::new("n", 4)
            .unwrap()
            .with_sparse_refine_k(32)
            .with_sparse_refine_layers(l)
            .with_sparse_refine_iter(true);
        cfg.validate().unwrap();
        let mc = cfg.to_model_config().unwrap();
        assert_eq!(mc.sparse_refine_iter, Some(true));
        assert_eq!(FoloV2Config::from_model_config(&mc).unwrap(), cfg);
    }

    // 2. Standalone SparseQueryRefiner::with_iterative rejects layers < 2, is idempotent when already
    //    enabled (preserving learned iter_gammas), and allocates on query_proj.weight.device().
    let mut rng = Rng::seed(1);
    let sp1 = SparseQueryRefiner::new(
        [8, 12, 16],
        [8, 16, 32],
        16,
        1,
        16,
        2,
        4,
        3,
        false,
        &mut Init::new(&mut rng),
    )
    .unwrap();
    assert!(sp1.with_iterative(true).is_err());

    let sp_idemp = small_iter_refiner(3, true, 4, 3, false, &mut Rng::seed(2));
    assert!(sp_idemp.is_iterative() && sp_idemp.iter_gammas().len() == 2);
    randomize_iter_gammas(&sp_idemp, &mut Rng::seed(3));
    let before_g: Vec<Vec<f32>> = sp_idemp.iter_gammas().iter().map(f32v).collect();
    let sp_idemp = sp_idemp.with_iterative(true).unwrap();
    let after_g: Vec<Vec<f32>> = sp_idemp.iter_gammas().iter().map(f32v).collect();
    assert_eq!(before_g, after_g, "with_iterative(true) must preserve learned gates when already enabled");
    let sp_cleared = sp_idemp.with_iterative(false).unwrap();
    assert!(!sp_cleared.is_iterative() && sp_cleared.iter_gammas().is_empty());

    // 2b. FoloV2Model::plan_signature() distinguishes sparse_refine_iter = false vs true.
    let m_sig_off = FoloV2Model::with_rng(
        FoloV2Config::new("n", 4).unwrap().with_sparse_refine_k(16).with_sparse_refine_layers(2),
        &mut Rng::seed(5),
    )
    .unwrap();
    let m_sig_on = FoloV2Model::with_rng(
        FoloV2Config::new("n", 4)
            .unwrap()
            .with_sparse_refine_k(16)
            .with_sparse_refine_layers(2)
            .with_sparse_refine_iter(true),
        &mut Rng::seed(5),
    )
    .unwrap();
    assert_ne!(
        m_sig_off.plan_signature(),
        m_sig_on.plan_signature(),
        "plan_signature() must hash iterative state"
    );

    // 3. Default sparse_refine_iter == false is omitted from both FoloV2Config & ModelConfig JSON.
    let off_cfg = FoloV2Config::new("n", 80).unwrap().with_sparse_refine_k(300).with_sparse_refine_layers(2);
    assert!(!serde_json::to_string(&off_cfg).unwrap().contains("sparse_refine_iter"));
    assert!(
        !serde_json::to_string(&off_cfg.to_model_config().unwrap()).unwrap().contains("sparse_refine_iter")
    );

    // 4. Exact parameter delta == (L - 1) * d_q, StandardGroups::bn routing, and auto_batch parity.
    for (scale, layers) in [("n", 2usize), ("s", 3), ("l", 2), ("l", 3)] {
        let d_q = default_sparse_dim(scale);
        let cfg_off =
            FoloV2Config::new(scale, 80).unwrap().with_sparse_refine_k(300).with_sparse_refine_layers(layers);
        let cfg_on = cfg_off.clone().with_sparse_refine_iter(true);
        let m_off = FoloV2Model::with_rng(cfg_off.clone(), &mut Rng::seed(7)).unwrap();
        let m_on = FoloV2Model::with_rng(cfg_on.clone(), &mut Rng::seed(7)).unwrap();
        assert_eq!(
            param_count(&m_on) - param_count(&m_off),
            (layers - 1) * d_q,
            "scale={scale} layers={layers}: expected strictly (L-1)*d_q extra params"
        );

        let sg = StandardGroups::from_module(&m_on);
        for i in 0..(layers - 1) {
            let name = format!("head.sparse.iter_gamma{i}");
            assert!(
                sg.bn.iter().any(|(n, _)| n == &name)
                    && sg.decay.iter().all(|(n, _)| n != &name)
                    && sg.bias.iter().all(|(n, _)| n != &name),
                "{name} must be routed strictly into StandardGroups::bn (no WD / no Muon)"
            );
        }

        // auto_batch exact model_params parity + strictly larger per_sample_bytes (main, O2O, and CDN).
        for (head, cdn) in [(HeadMode::O2m, false), (HeadMode::O2o, false), (HeadMode::O2m, true)] {
            let mut tc_off = TrainConfig::for_arch(format!("folo2-{scale}"));
            tc_off.head = head;
            tc_off.v2_sparse_refine_k = Some(300);
            tc_off.v2_sparse_refine_layers = Some(layers);
            tc_off.sparse_cdn_gain = if cdn { 1.0 } else { 0.0 };
            let mut tc_on = tc_off.clone();
            tc_on.v2_sparse_refine_iter = Some(true);
            let req_off = AutoBatchRequest::from_train_config(&tc_off, 80, 100, None, None, None).unwrap();
            let req_on = AutoBatchRequest::from_train_config(&tc_on, 80, 100, None, None, None).unwrap();
            let fp_off = estimate_training_footprint(&req_off).unwrap();
            let fp_on = estimate_training_footprint(&req_on).unwrap();
            if head == HeadMode::O2m {
                assert_eq!(fp_off.model_params, m_off.num_parameters());
                assert_eq!(fp_on.model_params, m_on.num_parameters());
            }
            assert_eq!(fp_on.model_params - fp_off.model_params, (layers - 1) * d_q);
            assert!(
                fp_on.per_sample_bytes > fp_off.per_sample_bytes,
                "scale={scale} L={layers} head={head:?} cdn={cdn}: expected iterative per_sample_bytes > baseline"
            );
        }
    }
}

#[test]
fn sparse_refine_iter_step0_bit_exact_identity_cpu_and_gpu() {
    let x = Tensor::rand_uniform([2, 3, 64, 64], 0.0, 1.0, &mut Rng::seed(771));
    for (mode, iou_head, layers, dfl_margin) in [
        (HeadMode::O2m, false, 2, 0u32),
        (HeadMode::O2m, true, 3, 0),
        (HeadMode::O2o, true, 2, 0),
        (HeadMode::O2m, true, 2, 2),
    ] {
        let mut base_cfg = FoloV2Config::new("n", 4).unwrap().with_head(mode).with_iou_head(iou_head);
        base_cfg.dfl_margin = dfl_margin;
        let non_iter_cfg = base_cfg.clone().with_sparse_refine_k(32).with_sparse_refine_layers(layers);
        let iter_cfg = non_iter_cfg.clone().with_sparse_refine_iter(true);

        let base = FoloV2Model::with_rng(base_cfg, &mut Rng::seed(23)).unwrap();
        let non_iter = FoloV2Model::with_rng(non_iter_cfg, &mut Rng::seed(23)).unwrap();
        let iter_m = FoloV2Model::with_rng(iter_cfg, &mut Rng::seed(23)).unwrap();

        for train in [true, false] {
            if train {
                base.train();
                non_iter.train();
                iter_m.train();
            } else {
                base.eval();
                non_iter.eval();
                iter_m.eval();
            }
            let ob = base.forward(&x).unwrap();
            let on = non_iter.forward(&x).unwrap();
            let oi = iter_m.forward(&x).unwrap();
            assert_eq!(f32v(&ob.box_raw), f32v(&oi.box_raw), "CPU step-0 box vs base");
            assert_eq!(f32v(&ob.cls_raw), f32v(&oi.cls_raw), "CPU step-0 cls vs base");
            assert_eq!(f32v(&on.box_raw), f32v(&oi.box_raw), "CPU step-0 box vs non-iter");
            assert_eq!(f32v(&on.cls_raw), f32v(&oi.cls_raw), "CPU step-0 cls vs non-iter");
            assert_eq!(ob.iou_raw.as_ref().map(f32v), oi.iou_raw.as_ref().map(f32v), "CPU step-0 iou");
            assert_eq!(
                ob.o2o.as_ref().map(|(b, c)| (f32v(b), f32v(c))),
                oi.o2o.as_ref().map(|(b, c)| (f32v(b), f32v(c))),
                "CPU step-0 o2o"
            );
        }

        if let Some((dev, _)) = hardware_gpu() {
            let mut bm = base;
            let mut im = iter_m;
            bm.to_device(dev).unwrap();
            im.to_device(dev).unwrap();
            bm.eval();
            im.eval();
            let xg = x.to_device(dev).unwrap();
            let _g = no_grad();
            let ob = bm.forward(&xg).unwrap();
            let oi = im.forward(&xg).unwrap();
            assert_eq!(f32v(&ob.box_raw), f32v(&oi.box_raw), "GPU step-0 box");
            assert_eq!(f32v(&ob.cls_raw), f32v(&oi.cls_raw), "GPU step-0 cls");
        }
    }
}

#[test]
fn sparse_refine_iter_grad_flow_active_delta_and_finite_diff_check() {
    for (layers, dfl_margin) in [(2usize, 0u32), (3, 0), (2, 2)] {
        let mut rng = Rng::seed(310 + layers as u64);
        let sp_off = small_iter_refiner(layers, false, 4, 3, true, &mut Rng::seed(310 + layers as u64))
            .with_dfl_margin(dfl_margin);
        let sp_on = small_iter_refiner(layers, true, 4, 3, true, &mut Rng::seed(310 + layers as u64))
            .with_dfl_margin(dfl_margin);

        // 1. Even when iter_gamma is still 0 (first step after delta_* becomes non-zero),
        //    iter_gamma0..iter_gamma{L-2} already receive non-zero finite gradients!
        randomize_sparse_shared(&sp_off, &mut Rng::seed(410 + layers as u64));
        randomize_sparse_shared(&sp_on, &mut Rng::seed(410 + layers as u64));
        assert_shared_params_identical(&sp_off, &sp_on);
        let ([p3, p4, p5], bx, cx, ix) = small_inputs(2, 4, 3, &mut rng);
        let (rb0, rc0, ri0) = sp_on.refine([&p3, &p4, &p5], &bx, &cx, Some(&ix), 32, 32).unwrap();
        let loss0 = rb0
            .square()
            .unwrap()
            .mean_all()
            .unwrap()
            .add(&rc0.square().unwrap().mean_all().unwrap())
            .unwrap()
            .add(&ri0.unwrap().square().unwrap().mean_all().unwrap())
            .unwrap();
        let g0 = loss0.backward().unwrap();
        for (i, gamma) in sp_on.iter_gammas().iter().enumerate() {
            let gv = f32v(g0.get(gamma).unwrap_or_else(|| panic!("missing grad on iter_gamma{i}")));
            assert!(
                gv.iter().all(|v| v.is_finite()) && gv.iter().any(|v| v.abs() > 1e-6),
                "L={layers} iter_gamma{i} must get non-zero grad at zero init"
            );
        }

        // 2. Perturb ONLY iter_gammas on sp_on (keeping all shared weights bit-identical to sp_off):
        //    outputs diverge cleanly strictly due to iterative box re-sampling + iter_gamma, and every
        //    parameter + input receives non-zero finite gradients.
        randomize_iter_gammas(&sp_on, &mut Rng::seed(510 + layers as u64));
        assert_shared_params_identical(&sp_off, &sp_on);
        let (rb_off, rc_off, _) = sp_off.refine([&p3, &p4, &p5], &bx, &cx, Some(&ix), 32, 32).unwrap();
        let (p3g, p4g, p5g, bxg, cxg, ixg) = (
            p3.detach().requires_grad_(),
            p4.detach().requires_grad_(),
            p5.detach().requires_grad_(),
            bx.detach().requires_grad_(),
            cx.detach().requires_grad_(),
            ix.detach().requires_grad_(),
        );
        let (rb_on, rc_on, ri_on) = sp_on.refine([&p3g, &p4g, &p5g], &bxg, &cxg, Some(&ixg), 32, 32).unwrap();
        let diff_box: f32 =
            f32v(&rb_on).iter().zip(f32v(&rb_off)).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        let diff_cls: f32 =
            f32v(&rc_on).iter().zip(f32v(&rc_off)).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(
            diff_box > 1e-4 && diff_cls > 1e-4,
            "L={layers}: iterative outputs must differ from non-iter"
        );

        let loss = rb_on
            .square()
            .unwrap()
            .mean_all()
            .unwrap()
            .add(&rc_on.square().unwrap().mean_all().unwrap())
            .unwrap()
            .add(&ri_on.unwrap().square().unwrap().mean_all().unwrap())
            .unwrap();
        let grads = loss.backward().unwrap();
        assert_all_params_finite_nonzero(&sp_on, &grads, 1e-7);
        for (tag, t) in
            [("p3", &p3g), ("p4", &p4g), ("p5", &p5g), ("box", &bxg), ("cls", &cxg), ("iou", &ixg)]
        {
            let gv = f32v(grads.get(t).unwrap_or_else(|| panic!("missing input grad {tag}")));
            assert!(
                gv.iter().all(|v| v.is_finite()) && gv.iter().any(|v| v.abs() > 1e-7),
                "L={layers} non-zero finite grad on {tag}"
            );
        }

        // 3. Finite-difference gradient check through iterative box decode, 9-pt re-sample,
        //    pairwise box relations, and iter_gamma injection.
        let mut fd_rng = Rng::seed(610 + layers as u64);
        let wb = Tensor::randn(rb_on.dims(), 0.0, 0.5, &mut fd_rng);
        let wc = Tensor::randn(rc_on.dims(), 0.0, 0.5, &mut fd_rng);
        let wi = Tensor::randn(ix.dims(), 0.0, 0.5, &mut fd_rng);
        let opts = GradCheck { eps: 5e-3, atol: 3e-3, rtol: 2e-2, max_checks: 40, seed: 620 + layers as u64 };
        grad_check_with(
            |v| {
                let (rb, rc, ri) = sp_on
                    .refine([&v[0], &v[1], &v[2]], &v[3], &v[4], Some(&v[5]), 32, 32)
                    .map_err(|e| CoreError::Autograd(e.to_string()))?;
                rb.mul(&wb)?
                    .mean_all()?
                    .add(&rc.mul(&wc)?.mean_all()?)?
                    .add(&ri.unwrap().mul(&wi)?.mean_all()?)
            },
            &[p3.clone(), p4.clone(), p5.clone(), bx.clone(), cx.clone(), ix.clone()],
            &opts,
        )
        .unwrap();
    }
}

#[test]
fn sparse_refine_iter_cdn_aux_zero_leakage_and_fd_check() {
    let loss_cfg = LossConfig { reg_max: 4, ..LossConfig::default() };
    let targets = sample_targets_32();
    let targets_empty = vec![
        ImageTargets { boxes: Vec::new(), labels: Vec::new(), weights: None },
        ImageTargets { boxes: Vec::new(), labels: Vec::new(), weights: None },
    ];

    for (layers, dfl_margin) in [(2usize, 0u32), (3, 0), (2, 2)] {
        let sp_off = small_iter_refiner(layers, false, 4, 3, true, &mut Rng::seed(700 + layers as u64))
            .with_dfl_margin(dfl_margin);
        let sp_on = small_iter_refiner(layers, true, 4, 3, true, &mut Rng::seed(700 + layers as u64))
            .with_dfl_margin(dfl_margin);
        randomize_sparse_shared(&sp_off, &mut Rng::seed(710 + layers as u64));
        randomize_sparse_shared(&sp_on, &mut Rng::seed(710 + layers as u64));
        randomize_iter_gammas(&sp_on, &mut Rng::seed(715 + layers as u64));
        assert_shared_params_identical(&sp_off, &sp_on);
        let ([p3, p4, p5], bx, cx, ix) = small_inputs(2, 4, 3, &mut Rng::seed(720 + layers as u64));

        // Zero GT leakage: matching outputs + aux_layers are bit-identical with vs without CDN.
        let ctx_aux = SparseTrainContext { want_aux_layers: true, cdn: None };
        let ctx_both = SparseTrainContext {
            want_aux_layers: true,
            cdn: Some(SparseCdnInput {
                targets: &targets,
                cdn_cfg: CdnConfig::with_groups(3),
                loss_cfg: &loss_cfg,
                iou_loss_gain: 1.0,
                cdn_gain: 1.0,
                seed: sparse_cdn_seed(42, 0, 0, 0),
            }),
        };
        let out_no_cdn =
            sp_on.refine_with_train([&p3, &p4, &p5], &bx, &cx, Some(&ix), 32, 32, Some(&ctx_aux)).unwrap();
        let out_cdn =
            sp_on.refine_with_train([&p3, &p4, &p5], &bx, &cx, Some(&ix), 32, 32, Some(&ctx_both)).unwrap();
        assert_eq!(out_cdn.train.aux_layers.len(), layers - 1);
        assert_eq!(f32v(&out_no_cdn.box_raw), f32v(&out_cdn.box_raw), "zero GT leakage box");
        assert_eq!(f32v(&out_no_cdn.cls_raw), f32v(&out_cdn.cls_raw), "zero GT leakage cls");
        for (a, b) in out_no_cdn.train.aux_layers.iter().zip(&out_cdn.train.aux_layers) {
            assert_eq!(f32v(&a.0), f32v(&b.0), "zero GT leakage aux box");
            assert_eq!(f32v(&a.1), f32v(&b.1), "zero GT leakage aux cls");
        }

        // CDN loss with active iterative re-sampling is finite, positive, and differs from non-iterative CDN.
        let out_off =
            sp_off.refine_with_train([&p3, &p4, &p5], &bx, &cx, Some(&ix), 32, 32, Some(&ctx_both)).unwrap();
        let cdn_on = out_cdn.train.cdn_loss.as_ref().unwrap();
        let cdn_off = out_off.train.cdn_loss.as_ref().unwrap();
        let v_on = f32v(cdn_on)[0];
        let v_off = f32v(cdn_off)[0];
        assert!(v_on.is_finite() && v_on > 0.0, "L={layers} cdn_loss={v_on}");
        assert!((v_on - v_off).abs() > 1e-4, "L={layers}: iterative CDN loss must differ from non-iter");

        // Backward through CDN loss alone produces finite non-zero gradients on iter_gamma*, delta_box,
        // query_proj, and [p3, p4, p5].
        let (p3g, p4g, p5g) =
            (p3.detach().requires_grad_(), p4.detach().requires_grad_(), p5.detach().requires_grad_());
        let out_g = sp_on
            .refine_with_train([&p3g, &p4g, &p5g], &bx, &cx, Some(&ix), 32, 32, Some(&ctx_both))
            .unwrap();
        let grads = out_g.train.cdn_loss.unwrap().backward().unwrap();
        assert_all_params_finite_nonzero(&sp_on, &grads, 1e-7);
        for (tag, t) in [("p3", &p3g), ("p4", &p4g), ("p5", &p5g)] {
            let gv = f32v(grads.get(t).unwrap());
            assert!(
                gv.iter().all(|v| v.is_finite()) && gv.iter().any(|v| v.abs() > 1e-7),
                "L={layers} CDN grad on {tag}"
            );
        }

        // Empty-GT batch produces graph-connected zero CDN loss.
        let ctx_empty = SparseTrainContext {
            want_aux_layers: false,
            cdn: Some(SparseCdnInput {
                targets: &targets_empty,
                cdn_cfg: CdnConfig::with_groups(2),
                loss_cfg: &loss_cfg,
                iou_loss_gain: 1.0,
                cdn_gain: 1.0,
                seed: sparse_cdn_seed(42, 0, 1, 0),
            }),
        };
        let out_empty =
            sp_on.refine_with_train([&p3, &p4, &p5], &bx, &cx, Some(&ix), 32, 32, Some(&ctx_empty)).unwrap();
        assert_eq!(f32v(out_empty.train.cdn_loss.as_ref().unwrap())[0], 0.0);

        // Finite-difference gradient check on iterative CDN loss w.r.t. [p3, p4, p5]:
        // 1) Pure classification loss (box_gain = 0, iou_loss_gain = 0) has zero detached weights
        //    (no CIoU detached `alpha` or `iou_det`), verifying exact iterative CDN autograd tightly.
        // 2) Combined box + cls loss (box_gain = 1.0, cls_gain = 0.5, iou_loss_gain = 0) also checks
        //    CIoU + Charbonnier L1 gradients through `decode_dn_boxes_raw` and iterative re-sampling.
        for (tag, fd_loss_cfg, atol, rtol) in [
            (
                "cls-exact",
                LossConfig { reg_max: 4, box_gain: 0.0, cls_gain: 1.0, ..LossConfig::default() },
                1e-3,
                1e-2,
            ),
            (
                "box+cls",
                LossConfig { reg_max: 4, box_gain: 1.0, cls_gain: 0.5, ..LossConfig::default() },
                3e-3,
                2.5e-2,
            ),
        ] {
            let ctx_fd = SparseTrainContext {
                want_aux_layers: false,
                cdn: Some(SparseCdnInput {
                    targets: &targets,
                    cdn_cfg: CdnConfig::with_groups(3),
                    loss_cfg: &fd_loss_cfg,
                    iou_loss_gain: 0.0,
                    cdn_gain: 1.0,
                    seed: sparse_cdn_seed(42, 0, 0, 0),
                }),
            };
            let opts = GradCheck { eps: 5e-3, atol, rtol, max_checks: 32, seed: 730 + layers as u64 };
            grad_check_with(
                |v| {
                    let res = sp_on
                        .refine_with_train_inner(
                            [&v[0], &v[1], &v[2]],
                            &bx,
                            &cx,
                            Some(&ix),
                            32,
                            32,
                            Some(&ctx_fd),
                        )
                        .map_err(|e| CoreError::Autograd(e.to_string()))?;
                    Ok(res.train.cdn_loss.unwrap())
                },
                &[p3.clone(), p4.clone(), p5.clone()],
                &opts,
            )
            .unwrap_or_else(|e| panic!("L={layers} margin={dfl_margin} CDN FD ({tag}): {e}"));
        }
    }
}

#[test]
fn sparse_refine_iter_save_load_fuse_and_trainer_transfer() {
    let dir = TestDir::new("sparse-iter-rt-transfer");
    let cfg = FoloV2Config::new("n", 2)
        .unwrap()
        .with_iou_head(true)
        .with_sparse_refine_k(16)
        .with_sparse_refine_layers(2)
        .with_sparse_refine_iter(true);
    let mut m = FoloV2Model::with_rng(cfg.clone(), &mut Rng::seed(801)).unwrap();
    randomize_sparse_shared(m.head.sparse.as_ref().unwrap(), &mut Rng::seed(802));
    randomize_iter_gammas(m.head.sparse.as_ref().unwrap(), &mut Rng::seed(803));
    m.eval();
    let x = Tensor::rand_uniform([1, 3, 64, 64], 0.0, 1.0, &mut Rng::seed(803));
    let unfused = {
        let _g = no_grad();
        m.forward(&x).unwrap()
    };

    // Save -> reload (Training & Inference) -> fuse parity.
    let iter_path = dir.join("sparse_iter.folo");
    m.save(&iter_path).unwrap();
    let (loaded, rep) =
        FoloV2Model::from_file(&ModelFile::open(&iter_path).unwrap(), folo_nn::io::Purpose::Training)
            .unwrap();
    assert!(rep.skipped.is_empty() && rep.missing.is_empty() && loaded.config() == &cfg);
    loaded.eval();
    let rt = {
        let _g = no_grad();
        loaded.forward(&x).unwrap()
    };
    assert_eq!(f32v(&unfused.box_raw), f32v(&rt.box_raw));
    assert_eq!(f32v(&unfused.cls_raw), f32v(&rt.cls_raw));

    m.fuse().unwrap();
    let fused = {
        let _g = no_grad();
        m.forward(&x).unwrap()
    };
    assert_tensors_close(&unfused.box_raw, &fused.box_raw, 1e-4, "sparse_iter fuse box");
    assert_tensors_close(&unfused.cls_raw, &fused.cls_raw, 1e-4, "sparse_iter fuse cls");

    // TrainConfig validation matrix.
    let mut v1_bad = TrainConfig::for_arch("folo-n");
    v1_bad.v2_sparse_refine_iter = Some(true);
    assert!(v1_bad.validate().is_err());

    for (k, l, transfer, expect_ok) in [
        (None, None, false, false),
        (Some(16), None, false, false),
        (Some(16), Some(1), false, false),
        (Some(0), Some(2), false, false),
        (Some(16), Some(2), false, true),
        (None, None, true, true),
        (Some(16), Some(1), true, false),
        (Some(0), None, true, false),
    ] {
        let mut tc = TrainConfig::for_arch("folo2-n");
        tc.transfer = transfer;
        tc.v2_sparse_refine_k = k;
        tc.v2_sparse_refine_layers = l;
        tc.v2_sparse_refine_iter = Some(true);
        assert_eq!(tc.validate().is_ok(), expect_ok, "k={k:?} l={l:?} transfer={transfer}");
    }

    // Trainer transfer tests:
    // (a) Source checkpoint with k=16, layers=2, iter=false -> enable ONLY v2_sparse_refine_iter=true.
    let classes = ["circle", "square"];
    let train_ds = tiny_synth_dataset(4, &classes, 64, 811);
    let val_ds = tiny_synth_dataset(2, &classes, 64, 812);
    let td = TrainData { train: train_ds, val: val_ds, classes: classes.iter().map(|&s| s.into()).collect() };

    let src_l2_path = dir.join("src_l2.folo");
    let mut src_l2 = FoloV2Model::with_rng(
        FoloV2Config::new("n", 2).unwrap().with_sparse_refine_k(16).with_sparse_refine_layers(2),
        &mut Rng::seed(813),
    )
    .unwrap();
    src_l2.set_classes(classes.iter().map(|&s| s.into()).collect()).unwrap();
    src_l2.save(&src_l2_path).unwrap();

    let mut tc = TrainConfig::for_arch("folo2-n");
    tc.epochs = 1;
    tc.batch = 2;
    tc.nbs = 2;
    tc.imgsz = 64;
    tc.workers = 0;
    tc.device = "cpu".into();
    tc.warmup_epochs = 0.0;
    tc.v2_sparse_refine_iter = Some(true);
    tc.sparse_aux_gain = 0.5;
    tc.sparse_cdn_gain = 0.5;
    tc.augment = folo_data::augment::AugmentConfig::none();
    let mut trainer = Trainer::new(
        tc.clone(),
        td.clone(),
        TrainOptions { weights: Some(src_l2_path), ..TrainOptions::default() },
    )
    .unwrap();
    let summary = trainer.run().unwrap();
    assert_eq!((summary.status, summary.epochs_completed), (RunStatus::Completed, 1));
    let v2_after = match trainer.detector() {
        crate::Detector::V2(v2) => v2,
        _ => panic!("expected folo2"),
    };
    assert!(v2_after.config().sparse_refine_iter);
    assert!(v2_after.head.sparse.as_ref().unwrap().is_iterative());
    assert_eq!(v2_after.head.sparse.as_ref().unwrap().iter_gammas().len(), 1);

    // (b) Source checkpoint with k=16, layers=1 -> requesting v2_sparse_refine_iter=true fails cleanly.
    let src_l1_path = dir.join("src_l1.folo");
    let mut src_l1 = FoloV2Model::with_rng(
        FoloV2Config::new("n", 2).unwrap().with_sparse_refine_k(16).with_sparse_refine_layers(1),
        &mut Rng::seed(814),
    )
    .unwrap();
    src_l1.set_classes(classes.iter().map(|&s| s.into()).collect()).unwrap();
    src_l1.save(&src_l1_path).unwrap();
    let mut tc_bad = tc.clone();
    tc_bad.sparse_aux_gain = 0.0;
    assert!(
        Trainer::new(
            tc_bad,
            td.clone(),
            TrainOptions { weights: Some(src_l1_path), ..TrainOptions::default() }
        )
        .is_err(),
        "transferring into sparse_refine_iter=true from layers=1 checkpoint must fail"
    );

    // (c) Source checkpoint with iter=true -> overriding layers=1 (without iter=true) clears sparse_refine_iter.
    let mut tc_down = TrainConfig::for_arch("folo2-n");
    tc_down.epochs = 1;
    tc_down.batch = 2;
    tc_down.nbs = 2;
    tc_down.imgsz = 64;
    tc_down.workers = 0;
    tc_down.device = "cpu".into();
    tc_down.v2_sparse_refine_layers = Some(1);
    let tr_down =
        Trainer::new(tc_down, td, TrainOptions { weights: Some(iter_path), ..TrainOptions::default() })
            .unwrap();
    if let crate::Detector::V2(v2) = tr_down.detector() {
        assert!(!v2.config().sparse_refine_iter && v2.config().sparse_refine_layers == 1);
    } else {
        panic!("expected folo2");
    }
}

#[test]
fn sparse_refine_iter_gpu_parity_amp_cdn_and_forward_plans() {
    let Some((dev, ctx)) = hardware_gpu() else {
        eprintln!("skipping sparse_refine_iter GPU parity test (no hardware GPU)");
        return;
    };

    // 1. Standalone SparseQueryRefiner (L=3, iterative=true, dfl_margin=2) CPU vs GPU F32 forward +
    //    Aux + CDN + backward parity (exercising fused GPU `try_sparse_geo_bias` across refreshed boxes),
    //    plus GPU device-aware `with_iterative(true)` gate allocation.
    let mut sp_dev = small_iter_refiner(2, false, 4, 3, false, &mut Rng::seed(900));
    sp_dev.to_device(dev).unwrap();
    let sp_dev = sp_dev.with_iterative(true).unwrap();
    assert_eq!(sp_dev.iter_gammas()[0].device(), dev);
    assert_eq!(sp_dev.iter_gammas()[0].dtype(), DType::F32);

    let mut rng = Rng::seed(901);
    let sp_cpu = small_iter_refiner(3, true, 4, 3, true, &mut rng).with_dfl_margin(2);
    randomize_sparse_shared(&sp_cpu, &mut rng);
    randomize_iter_gammas(&sp_cpu, &mut rng);
    let mut sp_gpu = small_iter_refiner(3, true, 4, 3, true, &mut Rng::seed(901)).with_dfl_margin(2);
    // Copy exact CPU params to GPU so both share bit-identical weights before to_device.
    {
        let _g = no_grad();
        for ((_, pc), (_, pg)) in sp_cpu.named_parameters().into_iter().zip(sp_gpu.named_parameters()) {
            pg.copy_from(&pc).unwrap();
        }
    }
    sp_gpu.to_device(dev).unwrap();

    let ([p3, p4, p5], bx, cx, ix) = small_inputs(2, 4, 3, &mut Rng::seed(902));
    let targets = sample_targets_32();
    let loss_cfg = LossConfig { reg_max: 4, ..LossConfig::default() };
    let train_ctx = SparseTrainContext {
        want_aux_layers: true,
        cdn: Some(SparseCdnInput {
            targets: &targets,
            cdn_cfg: CdnConfig::with_groups(3),
            loss_cfg: &loss_cfg,
            iou_loss_gain: 1.0,
            cdn_gain: 1.0,
            seed: sparse_cdn_seed(77, 1, 2, 0),
        }),
    };

    let (p3c, p4c, p5c, bxc, cxc, ixc) = (
        p3.detach().requires_grad_(),
        p4.detach().requires_grad_(),
        p5.detach().requires_grad_(),
        bx.detach().requires_grad_(),
        cx.detach().requires_grad_(),
        ix.detach().requires_grad_(),
    );
    let oc = sp_cpu
        .refine_with_train([&p3c, &p4c, &p5c], &bxc, &cxc, Some(&ixc), 32, 32, Some(&train_ctx))
        .unwrap();
    let mut lc = oc
        .box_raw
        .square()
        .unwrap()
        .mean_all()
        .unwrap()
        .add(&oc.cls_raw.square().unwrap().mean_all().unwrap())
        .unwrap()
        .add(&oc.iou_raw.as_ref().unwrap().square().unwrap().mean_all().unwrap())
        .unwrap()
        .add(oc.train.cdn_loss.as_ref().unwrap())
        .unwrap();
    for (ab, ac, ai) in &oc.train.aux_layers {
        lc = lc
            .add(&ab.square().unwrap().mean_all().unwrap())
            .unwrap()
            .add(&ac.square().unwrap().mean_all().unwrap())
            .unwrap()
            .add(&ai.as_ref().unwrap().square().unwrap().mean_all().unwrap())
            .unwrap();
    }
    let gc = lc.backward().unwrap();

    let (p3g, p4g, p5g, bxg, cxg, ixg) = (
        p3.to_device(dev).unwrap().detach().requires_grad_(),
        p4.to_device(dev).unwrap().detach().requires_grad_(),
        p5.to_device(dev).unwrap().detach().requires_grad_(),
        bx.to_device(dev).unwrap().detach().requires_grad_(),
        cx.to_device(dev).unwrap().detach().requires_grad_(),
        ix.to_device(dev).unwrap().detach().requires_grad_(),
    );
    let og = sp_gpu
        .refine_with_train([&p3g, &p4g, &p5g], &bxg, &cxg, Some(&ixg), 32, 32, Some(&train_ctx))
        .unwrap();
    assert_tensors_close(&oc.box_raw, &og.box_raw, 1e-4, "GPU iter box_raw");
    assert_tensors_close(&oc.cls_raw, &og.cls_raw, 1e-4, "GPU iter cls_raw");
    assert_tensors_close(
        oc.iou_raw.as_ref().unwrap(),
        og.iou_raw.as_ref().unwrap(),
        1e-4,
        "GPU iter iou_raw",
    );
    assert_tensors_close(
        oc.train.cdn_loss.as_ref().unwrap(),
        og.train.cdn_loss.as_ref().unwrap(),
        2e-4,
        "GPU iter cdn_loss",
    );
    for (i, (a, b)) in oc.train.aux_layers.iter().zip(&og.train.aux_layers).enumerate() {
        assert_tensors_close(&a.0, &b.0, 1e-4, &format!("GPU iter aux[{i}] box"));
        assert_tensors_close(&a.1, &b.1, 1e-4, &format!("GPU iter aux[{i}] cls"));
    }

    let mut lg = og
        .box_raw
        .square()
        .unwrap()
        .mean_all()
        .unwrap()
        .add(&og.cls_raw.square().unwrap().mean_all().unwrap())
        .unwrap()
        .add(&og.iou_raw.as_ref().unwrap().square().unwrap().mean_all().unwrap())
        .unwrap()
        .add(og.train.cdn_loss.as_ref().unwrap())
        .unwrap();
    for (ab, ac, ai) in &og.train.aux_layers {
        lg = lg
            .add(&ab.square().unwrap().mean_all().unwrap())
            .unwrap()
            .add(&ac.square().unwrap().mean_all().unwrap())
            .unwrap()
            .add(&ai.as_ref().unwrap().square().unwrap().mean_all().unwrap())
            .unwrap();
    }
    let gg = lg.backward().unwrap();
    for ((name, pc), (_, pg)) in sp_cpu.named_parameters().into_iter().zip(sp_gpu.named_parameters()) {
        assert_tensors_close(
            gc.get(&pc).unwrap(),
            gg.get(&pg).unwrap(),
            5e-4,
            &format!("GPU iter param grad `{name}`"),
        );
    }

    // 2. Full FoloV2Model GPU F16 AMP forward/backward + fused F16 ForwardPlans bit-exact replay.
    if ctx.caps().shader_f16 {
        // Use k = 96 >= A (84 at 64x64) so F16-vs-F32 rounding cannot flip border anchors across
        // top-K ties on freshly random-init class logits while still testing full iterative F16 math.
        let cfg = FoloV2Config::new("n", 4)
            .unwrap()
            .with_iou_head(true)
            .with_sparse_refine_k(96)
            .with_sparse_refine_layers(2)
            .with_sparse_refine_iter(true);
        let m_cpu = FoloV2Model::with_rng(cfg, &mut Rng::seed(951)).unwrap();
        randomize_sparse_shared(m_cpu.head.sparse.as_ref().unwrap(), &mut Rng::seed(952));
        randomize_iter_gammas(m_cpu.head.sparse.as_ref().unwrap(), &mut Rng::seed(954));
        let x = Tensor::rand_uniform([1, 3, 64, 64], 0.0, 1.0, &mut Rng::seed(953));

        // AMP training step produces finite grads on iter_gamma0.
        let mut m_amp = FoloV2Model::with_rng(m_cpu.config().clone(), &mut Rng::seed(951)).unwrap();
        {
            let _g = no_grad();
            for ((_, a), (_, b)) in m_cpu.named_parameters().into_iter().zip(m_amp.named_parameters()) {
                b.copy_from(&a).unwrap();
            }
        }
        m_amp.to_device(dev).unwrap();
        m_amp.train();
        let xg = x.to_device(dev).unwrap();
        let g_amp = with_autocast(true, || {
            let out = m_amp.forward(&xg).unwrap();
            out.box_raw
                .to_dtype(DType::F32)
                .unwrap()
                .square()
                .unwrap()
                .mean_all()
                .unwrap()
                .add(&out.cls_raw.to_dtype(DType::F32).unwrap().square().unwrap().mean_all().unwrap())
                .unwrap()
                .backward()
                .unwrap()
        });
        let gamma0 = &m_amp.head.sparse.as_ref().unwrap().iter_gammas()[0];
        let g_vals = f32v(g_amp.get(gamma0).expect("AMP grad missing on iter_gamma0"));
        assert!(
            g_vals.iter().all(|v| v.is_finite()) && g_vals.iter().any(|v| v.abs() > 1e-7),
            "AMP iter_gamma0 must have finite non-zero grad"
        );

        // Fused F16 ForwardPlans bit-exact replay.
        m_cpu.eval();
        let ref_out = {
            let _g = no_grad();
            m_cpu.forward(&x).unwrap()
        };
        let mut m_f16 = m_cpu.fused_eval_clone().unwrap();
        m_f16.to_dtype(DType::F16).unwrap();
        m_f16.to_device(dev).unwrap();
        m_f16.set_forward_plans(true);
        let x_f16 = xg.to_dtype(DType::F16).unwrap();
        let _g = no_grad();
        let r0 = m_f16.forward(&x_f16).unwrap();
        let r1 = m_f16.forward(&x_f16).unwrap();
        let r2 = m_f16.forward(&x_f16).unwrap();
        assert!(m_f16.plan_replays() > 0, "ForwardPlans refused: {:?}", m_f16.plan_refusal());
        assert_eq!(
            r1.box_raw.to_cpu_storage().unwrap().as_bytes(),
            r2.box_raw.to_cpu_storage().unwrap().as_bytes()
        );
        assert_eq!(
            r1.cls_raw.to_cpu_storage().unwrap().as_bytes(),
            r2.cls_raw.to_cpu_storage().unwrap().as_bytes()
        );
        assert_tensors_close(&ref_out.box_raw, &r0.box_raw, 5e-2, "GPU F16 iter box vs CPU");
        assert_tensors_close(&ref_out.cls_raw, &r0.cls_raw, 5e-2, "GPU F16 iter cls vs CPU");
    }

    assert!(ctx.kernels_without_registry().is_empty());
}
