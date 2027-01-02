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

use super::tests::{
    assert_close_triple, assert_head_eq, assert_leaves_nonzero, assert_module_grads_close,
    assert_plan_replays, cdn_ctx, fp_of_tc, leaf, leaf_on, param_count, randomize_iter_gammas,
    randomize_sparse, sample_targets_32, save_v2, small_inputs, small_refiner_raw, sparse_of, sparse_v2_cfg,
    sq_mean_loss, tiny_train_data, tiny_v2_train_cfg, v2_model, weighted_triple,
};
use super::*;
use crate::loss::{ImageTargets, LossConfig};
use crate::model::HeadMode;
use crate::model::v2::{FoloV2Config, FoloV2Model};
use crate::test_util::{
    assert_all_params_finite_nonzero, assert_tensors_close, copy_matching_state, f32v, hardware_gpu,
};
use crate::train::{TrainConfig, TrainOptions, Trainer};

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

#[test]
fn sparse_refine_iter_config_validation_param_budget_groups_and_footprint() {
    for (k, layers) in [(0, 0), (32, 0), (32, 1)] {
        assert!(sparse_v2_cfg("n", 4, k, layers).with_sparse_refine_iter(true).validate().is_err());
    }
    for l in 2..=4 {
        let cfg = sparse_v2_cfg("n", 4, 32, l).with_sparse_refine_iter(true);
        cfg.validate().unwrap();
        let mc = cfg.to_model_config().unwrap();
        assert_eq!((mc.sparse_refine_iter, FoloV2Config::from_model_config(&mc).unwrap()), (Some(true), cfg));
    }
    assert!(small_refiner_raw(1, false, 4, 3, false, &mut Rng::seed(1)).with_iterative(true).is_err());

    let sp_idemp = small_refiner_raw(3, true, 4, 3, false, &mut Rng::seed(2));
    assert!(sp_idemp.is_iterative() && sp_idemp.iter_gammas().len() == 2);
    randomize_iter_gammas(&sp_idemp, &mut Rng::seed(3));
    let before_g: Vec<Vec<f32>> = sp_idemp.iter_gammas().iter().map(f32v).collect();
    let sp_idemp = sp_idemp.with_iterative(true).unwrap();
    assert_eq!(before_g, sp_idemp.iter_gammas().iter().map(f32v).collect::<Vec<_>>());
    let sp_cleared = sp_idemp.with_iterative(false).unwrap();
    assert!(!sp_cleared.is_iterative() && sp_cleared.iter_gammas().is_empty());

    let sig_cfg = sparse_v2_cfg("n", 4, 16, 2);
    assert_ne!(
        v2_model(sig_cfg.clone(), 5).plan_signature(),
        v2_model(sig_cfg.with_sparse_refine_iter(true), 5).plan_signature()
    );
    let off_cfg = sparse_v2_cfg("n", 80, 300, 2);
    for s in [
        serde_json::to_string(&off_cfg).unwrap(),
        serde_json::to_string(&off_cfg.to_model_config().unwrap()).unwrap(),
    ] {
        assert!(!s.contains("sparse_refine_iter"));
    }

    for (scale, layers) in [("n", 2usize), ("s", 3), ("l", 2), ("l", 3)] {
        let (d_q, cfg_off) = (default_sparse_dim(scale), sparse_v2_cfg(scale, 80, 300, layers));
        let (m_off, m_on) =
            (v2_model(cfg_off.clone(), 7), v2_model(cfg_off.with_sparse_refine_iter(true), 7));
        assert_eq!(param_count(&m_on) - param_count(&m_off), (layers - 1) * d_q);

        let sg = StandardGroups::from_module(&m_on);
        for i in 0..(layers - 1) {
            let name = format!("head.sparse.iter_gamma{i}");
            assert!(
                sg.bn.iter().any(|(n, _)| n == &name)
                    && sg.decay.iter().all(|(n, _)| n != &name)
                    && sg.bias.iter().all(|(n, _)| n != &name)
            );
        }
        for (head, cdn) in [(HeadMode::O2m, false), (HeadMode::O2o, false), (HeadMode::O2m, true)] {
            let tc_off = TrainConfig {
                head,
                v2_sparse_refine_k: Some(300),
                v2_sparse_refine_layers: Some(layers),
                sparse_cdn_gain: if cdn { 1.0 } else { 0.0 },
                ..TrainConfig::for_arch(format!("folo2-{scale}"))
            };
            let tc_on = TrainConfig { v2_sparse_refine_iter: Some(true), ..tc_off.clone() };
            let (fp_off, fp_on) = (fp_of_tc(&tc_off, 80, 100, None), fp_of_tc(&tc_on, 80, 100, None));
            if head == HeadMode::O2m {
                assert_eq!(
                    (fp_off.model_params, fp_on.model_params),
                    (m_off.num_parameters(), m_on.num_parameters())
                );
            }
            assert_eq!(fp_on.model_params - fp_off.model_params, (layers - 1) * d_q);
            assert!(fp_on.per_sample_bytes > fp_off.per_sample_bytes);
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
        let (base, non_iter, iter_m) = (
            v2_model(base_cfg, 23),
            v2_model(non_iter_cfg.clone(), 23),
            v2_model(non_iter_cfg.with_sparse_refine_iter(true), 23),
        );
        for train in [true, false] {
            [&base, &non_iter, &iter_m].into_iter().for_each(|m| m.set_training(train));
            let (ob, on, oi) =
                (base.forward(&x).unwrap(), non_iter.forward(&x).unwrap(), iter_m.forward(&x).unwrap());
            assert_head_eq(&ob, &oi, iou_head, train && mode == HeadMode::O2o, "CPU step-0 vs base");
            assert_eq!((f32v(&on.box_raw), f32v(&on.cls_raw)), (f32v(&oi.box_raw), f32v(&oi.cls_raw)));
        }
        if let Some((dev, _)) = hardware_gpu() {
            let (mut bm, mut im) = (base, iter_m);
            for m in [&mut bm, &mut im] {
                m.to_device(dev).unwrap();
                m.eval();
            }
            let (xg, _g) = (x.to_device(dev).unwrap(), no_grad());
            let (ob, oi) = (bm.forward(&xg).unwrap(), im.forward(&xg).unwrap());
            assert_eq!((f32v(&ob.box_raw), f32v(&ob.cls_raw)), (f32v(&oi.box_raw), f32v(&oi.cls_raw)));
        }
    }
}

fn iter_pair(
    layers: usize,
    dfl_margin: u32,
    seed: u64,
    rand_seed: u64,
) -> (SparseQueryRefiner, SparseQueryRefiner) {
    let mk = |it| small_refiner_raw(layers, it, 4, 3, true, &mut Rng::seed(seed)).with_dfl_margin(dfl_margin);
    let (sp_off, sp_on) = (mk(false), mk(true));
    randomize_sparse(&sp_off, &mut Rng::seed(rand_seed));
    randomize_sparse(&sp_on, &mut Rng::seed(rand_seed));
    assert_shared_params_identical(&sp_off, &sp_on);
    (sp_off, sp_on)
}

crate::short_fns!(
    fn iter_v2_model(nc: usize, k: usize, seed: u64, sp_seed: u64, gm_seed: u64) -> (FoloV2Config, FoloV2Model) => { let cfg = sparse_v2_cfg("n", nc, k, 2).with_iou_head(true).with_sparse_refine_iter(true); let m = v2_model(cfg.clone(), seed); randomize_sparse(sparse_of(&m), &mut Rng::seed(sp_seed)); randomize_iter_gammas(sparse_of(&m), &mut Rng::seed(gm_seed)); (cfg, m) };
);

#[test]
fn sparse_refine_iter_grad_flow_active_delta_and_finite_diff_check() {
    for (layers, dfl_margin) in [(2usize, 0u32), (3, 0), (2, 2)] {
        let mut rng = Rng::seed(310 + layers as u64);
        let (sp_off, sp_on) = iter_pair(layers, dfl_margin, 310 + layers as u64, 410 + layers as u64);
        // 1. Even when iter_gamma is still 0 (first step after delta_* becomes non-zero),
        //    iter_gamma0..iter_gamma{L-2} already receive non-zero finite gradients!
        let ([p3, p4, p5], bx, cx, ix) = small_inputs(2, 4, 3, &mut rng);
        let (rb0, rc0, ri0) = sp_on.refine([&p3, &p4, &p5], &bx, &cx, Some(&ix), 32, 32).unwrap();
        let g0 = sq_mean_loss(&rb0, &rc0, ri0.as_ref()).backward().unwrap();
        let tag = format!("L={layers}");
        for (i, gamma) in sp_on.iter_gammas().iter().enumerate() {
            assert_leaves_nonzero(&g0, &[("iter_gamma", gamma)], 1e-6, &format!("{tag} g{i}"));
        }

        randomize_iter_gammas(&sp_on, &mut Rng::seed(510 + layers as u64));
        assert_shared_params_identical(&sp_off, &sp_on);
        let (rb_off, rc_off, _) = sp_off.refine([&p3, &p4, &p5], &bx, &cx, Some(&ix), 32, 32).unwrap();
        let [p3g, p4g, p5g, bxg, cxg, ixg] = [&p3, &p4, &p5, &bx, &cx, &ix].map(leaf);
        let (rb_on, rc_on, ri_on) = sp_on.refine([&p3g, &p4g, &p5g], &bxg, &cxg, Some(&ixg), 32, 32).unwrap();
        let max_diff = |a: &Tensor, b: &Tensor| {
            f32v(a).iter().zip(f32v(b)).map(|(u, v)| (u - v).abs()).fold(0.0f32, f32::max)
        };
        assert!(max_diff(&rb_on, &rb_off) > 1e-4 && max_diff(&rc_on, &rc_off) > 1e-4, "{tag}");

        let grads = sq_mean_loss(&rb_on, &rc_on, ri_on.as_ref()).backward().unwrap();
        assert_all_params_finite_nonzero(&sp_on, &grads, 1e-7);
        let leaves = [("p3", &p3g), ("p4", &p4g), ("p5", &p5g), ("box", &bxg), ("cls", &cxg), ("iou", &ixg)];
        assert_leaves_nonzero(&grads, &leaves, 1e-7, &tag);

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
                weighted_triple(&rb, &rc, ri.as_ref().unwrap(), &wb, &wc, &wi)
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
    let targets_empty = vec![ImageTargets::default(); 2];

    for (layers, dfl_margin) in [(2usize, 0u32), (3, 0), (2, 2)] {
        let (sp_off, sp_on) = iter_pair(layers, dfl_margin, 700 + layers as u64, 710 + layers as u64);
        randomize_iter_gammas(&sp_on, &mut Rng::seed(715 + layers as u64));
        let ([p3, p4, p5], bx, cx, ix) = small_inputs(2, 4, 3, &mut Rng::seed(720 + layers as u64));

        // Zero GT leakage: matching outputs + aux_layers are bit-identical with vs without CDN.
        let ctx_aux = SparseTrainContext { want_aux_layers: true, cdn: None };
        let ctx_both = cdn_ctx(&targets, 3, &loss_cfg, 1.0, 1.0, sparse_cdn_seed(42, 0, 0, 0), true);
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
        let [p3g, p4g, p5g] = [&p3, &p4, &p5].map(leaf);
        let out_g = sp_on
            .refine_with_train([&p3g, &p4g, &p5g], &bx, &cx, Some(&ix), 32, 32, Some(&ctx_both))
            .unwrap();
        let grads = out_g.train.cdn_loss.unwrap().backward().unwrap();
        assert_all_params_finite_nonzero(&sp_on, &grads, 1e-7);
        assert_leaves_nonzero(
            &grads,
            &[("p3", &p3g), ("p4", &p4g), ("p5", &p5g)],
            1e-7,
            &format!("L={layers} CDN"),
        );

        let ctx_empty = cdn_ctx(&targets_empty, 2, &loss_cfg, 1.0, 1.0, sparse_cdn_seed(42, 0, 1, 0), false);
        let out_e =
            sp_on.refine_with_train([&p3, &p4, &p5], &bx, &cx, Some(&ix), 32, 32, Some(&ctx_empty)).unwrap();
        assert_eq!(f32v(out_e.train.cdn_loss.as_ref().unwrap())[0], 0.0);

        for (tag, box_g, cls_g, atol, rtol) in
            [("cls-exact", 0.0, 1.0, 1e-3, 1e-2), ("box+cls", 1.0, 0.5, 3e-3, 2.5e-2)]
        {
            let fd_cfg = LossConfig { reg_max: 4, box_gain: box_g, cls_gain: cls_g, ..Default::default() };
            let ctx_fd = cdn_ctx(&targets, 3, &fd_cfg, 0.0, 1.0, sparse_cdn_seed(42, 0, 0, 0), false);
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
    let (cfg, mut m) = iter_v2_model(2, 16, 801, 802, 803);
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
    assert!(
        TrainConfig { v2_sparse_refine_iter: Some(true), ..TrainConfig::for_arch("folo-n") }
            .validate()
            .is_err()
    );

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
        let tc = TrainConfig {
            transfer,
            v2_sparse_refine_k: k,
            v2_sparse_refine_layers: l,
            v2_sparse_refine_iter: Some(true),
            ..TrainConfig::for_arch("folo2-n")
        };
        assert_eq!(tc.validate().is_ok(), expect_ok, "k={k:?} l={l:?} transfer={transfer}");
    }

    // Trainer transfer tests:
    // (a) Source checkpoint with k=16, layers=2, iter=false -> enable ONLY v2_sparse_refine_iter=true.
    let td = tiny_train_data(4, 2, 811);
    let src_l2_path = save_v2(&dir, "src_l2.folo", sparse_v2_cfg("n", 2, 16, 2), &["circle", "square"], 813);
    let tc = TrainConfig {
        nbs: 2,
        warmup_epochs: 0.0,
        v2_sparse_refine_iter: Some(true),
        sparse_aux_gain: 0.5,
        sparse_cdn_gain: 0.5,
        ..tiny_v2_train_cfg()
    };
    let with_w = |c, p| Trainer::new(c, td.clone(), TrainOptions { weights: Some(p), ..Default::default() });
    let mut trainer = with_w(tc.clone(), src_l2_path).unwrap();
    let summary = trainer.run().unwrap();
    assert_eq!((summary.status, summary.epochs_completed), (RunStatus::Completed, 1));
    let v2_after = trainer.detector().as_v2().expect("expected folo2");
    assert!(v2_after.config().sparse_refine_iter);
    assert!(v2_after.head.sparse.as_ref().unwrap().is_iterative());
    assert_eq!(v2_after.head.sparse.as_ref().unwrap().iter_gammas().len(), 1);

    // (b) Source checkpoint with k=16, layers=1 -> requesting v2_sparse_refine_iter=true fails cleanly.
    let src_l1_path = save_v2(&dir, "src_l1.folo", sparse_v2_cfg("n", 2, 16, 1), &["circle", "square"], 814);
    assert!(
        with_w(TrainConfig { sparse_aux_gain: 0.0, ..tc }, src_l1_path).is_err(),
        "transferring into sparse_refine_iter=true from layers=1 checkpoint must fail"
    );

    // (c) Source checkpoint with iter=true -> overriding layers=1 (without iter=true) clears sparse_refine_iter.
    let tr_down =
        with_w(TrainConfig { nbs: 2, v2_sparse_refine_layers: Some(1), ..tiny_v2_train_cfg() }, iter_path)
            .unwrap();
    let v2 = tr_down.detector().as_v2().expect("expected folo2");
    assert!(!v2.config().sparse_refine_iter && v2.config().sparse_refine_layers == 1);
}

#[test]
fn sparse_refine_iter_gpu_parity_amp_cdn_and_forward_plans() {
    let Some((dev, ctx)) = hardware_gpu() else { return };
    let mut sp_dev = small_refiner_raw(2, false, 4, 3, false, &mut Rng::seed(900));
    sp_dev.to_device(dev).unwrap();
    let sp_dev = sp_dev.with_iterative(true).unwrap();
    assert_eq!((sp_dev.iter_gammas()[0].device(), sp_dev.iter_gammas()[0].dtype()), (dev, DType::F32));

    let mut rng = Rng::seed(901);
    let sp_cpu = small_refiner_raw(3, true, 4, 3, true, &mut rng).with_dfl_margin(2);
    randomize_sparse(&sp_cpu, &mut rng);
    randomize_iter_gammas(&sp_cpu, &mut rng);
    let mut sp_gpu = small_refiner_raw(3, true, 4, 3, true, &mut Rng::seed(901)).with_dfl_margin(2);
    copy_matching_state(&sp_cpu, &sp_gpu);
    sp_gpu.to_device(dev).unwrap();

    let ([p3, p4, p5], bx, cx, ix) = small_inputs(2, 4, 3, &mut Rng::seed(902));
    let targets = sample_targets_32();
    let loss_cfg = LossConfig { reg_max: 4, ..LossConfig::default() };
    let train_ctx = cdn_ctx(&targets, 3, &loss_cfg, 1.0, 1.0, sparse_cdn_seed(77, 1, 2, 0), true);
    let iter_total = |o: &SparseRefineOutput| {
        let base = sq_mean_loss(&o.box_raw, &o.cls_raw, o.iou_raw.as_ref())
            .add(o.train.cdn_loss.as_ref().unwrap())
            .unwrap();
        o.train
            .aux_layers
            .iter()
            .fold(base, |l, (ab, ac, ai)| l.add(&sq_mean_loss(ab, ac, ai.as_ref())).unwrap())
    };
    let run_on = |sp: &SparseQueryRefiner, d: folo_core::Device| {
        let [p3l, p4l, p5l, bxl, cxl, ixl] = [&p3, &p4, &p5, &bx, &cx, &ix].map(|t| leaf_on(t, d, true));
        let out = sp
            .refine_with_train([&p3l, &p4l, &p5l], &bxl, &cxl, Some(&ixl), 32, 32, Some(&train_ctx))
            .unwrap();
        let grads = iter_total(&out).backward().unwrap();
        (out, grads)
    };
    let ((oc, gc), (og, gg)) = (run_on(&sp_cpu, folo_core::Device::Cpu), run_on(&sp_gpu, dev));
    assert_close_triple(
        (&oc.box_raw, &oc.cls_raw, oc.iou_raw.as_ref()),
        (&og.box_raw, &og.cls_raw, og.iou_raw.as_ref()),
        1e-4,
        "GPU iter",
    );
    let (cl, gl) = (oc.train.cdn_loss.as_ref().unwrap(), og.train.cdn_loss.as_ref().unwrap());
    assert_tensors_close(cl, gl, 2e-4, "GPU iter cdn");
    for (i, (a, b)) in oc.train.aux_layers.iter().zip(&og.train.aux_layers).enumerate() {
        assert_close_triple((&a.0, &a.1, None), (&b.0, &b.1, None), 1e-4, &format!("GPU iter aux[{i}]"));
    }
    assert_module_grads_close(&sp_cpu, &gc, &sp_gpu, &gg, 5e-4, "GPU iter");

    if ctx.caps().shader_f16 {
        let (_, m_cpu) = iter_v2_model(4, 96, 951, 952, 954);
        let x = Tensor::rand_uniform([1, 3, 64, 64], 0.0, 1.0, &mut Rng::seed(953));
        let mut m_amp = v2_model(m_cpu.config().clone(), 951);
        copy_matching_state(&m_cpu, &m_amp);
        m_amp.to_device(dev).unwrap();
        m_amp.train();
        let xg = x.to_device(dev).unwrap();
        let g_amp = with_autocast(true, || {
            let out = m_amp.forward(&xg).unwrap();
            sq_mean_loss(&out.box_raw, &out.cls_raw, None).backward().unwrap()
        });
        assert_leaves_nonzero(&g_amp, &[("iter_gamma0", &sparse_of(&m_amp).iter_gammas()[0])], 1e-7, "AMP");

        m_cpu.eval();
        let ref_out = folo_core::with_no_grad(|| m_cpu.forward(&x).unwrap());
        let mut m_f16 = m_cpu.fused_eval_clone().unwrap();
        m_f16.to_dtype(DType::F16).unwrap();
        m_f16.to_device(dev).unwrap();
        m_f16.set_forward_plans(true);
        let _g = no_grad();
        let r0 = assert_plan_replays(&m_f16, &xg.to_dtype(DType::F16).unwrap(), "GPU F16 iter");
        assert_close_triple(
            (&ref_out.box_raw, &ref_out.cls_raw, None),
            (&r0.box_raw, &r0.cls_raw, None),
            5e-2,
            "GPU F16 iter",
        );
    }
    assert!(ctx.kernels_without_registry().is_empty());
}
