use std::collections::HashSet;

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, no_grad, with_autocast};
use folo_nn::amp::unscale_;
use folo_nn::io::ModelFile;
use folo_nn::optim::StandardGroups;
use folo_nn::{Error, GradScaler, Module, init};
use folo_test_support::TestDir;

use super::layer::GEO_MLP_MAX_ROWS;
use super::sample::{
    box_geometry_embedding, build_anchor_table, decode_topk_boxes, pairwise_box_relations_xyxy,
};
use super::*;
use crate::boxes::Xyxy;
use crate::model::HeadMode;
use crate::model::v2::{FoloV2Config, FoloV2Model};
use crate::test_util::{
    assert_all_params_finite_nonzero, assert_tensors_close, copy_matching_state, copy_uniform, f32v,
    hardware_gpu, randomize_linear, tiny_synth_dataset,
};
use crate::train::{
    AutoBatchRequest, TrainConfig, TrainData, TrainOptions, Trainer, estimate_training_footprint,
};

fn randomize_sparse(sp: &SparseQueryRefiner, rng: &mut Rng) {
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

#[test]
fn sparse_refine_cross_class_transfer_and_row_matching() {
    let tmp = TestDir::new("folo-sparse-class-transfer");
    let src_classes = ["cat", "dog", "bird"];
    let src_cfg = FoloV2Config::new("n", src_classes.len())
        .unwrap()
        .with_sparse_refine_k(32)
        .with_sparse_refine_layers(1);
    let mut src = FoloV2Model::with_rng(src_cfg, &mut Rng::seed(10)).unwrap();
    src.set_classes(src_classes.iter().map(|&s| s.into()).collect()).unwrap();

    // Give each class row in `head.sparse.delta_cls` a distinct, easily identifiable nonzero signature.
    let d_q = src.head.sparse.as_ref().unwrap().d_q;
    {
        let _g = no_grad();
        let sp = src.head.sparse.as_ref().unwrap();
        let mut w = vec![0.0f32; 3 * d_q];
        for c in 0..3 {
            for j in 0..d_q {
                w[c * d_q + j] = (c + 1) as f32 * 10.0 + j as f32 * 0.01;
            }
        }
        init::copy_(&sp.delta_cls.weight, &Tensor::from_vec(w, [3, d_q]).unwrap()).unwrap();
        init::copy_(
            sp.delta_cls.bias.as_ref().unwrap(),
            &Tensor::from_vec(vec![1.25f32, 2.5, 3.75], [3]).unwrap(),
        )
        .unwrap();
    }
    let src_path = tmp.join("src_sparse.folo");
    src.save(&src_path).unwrap();
    let file = ModelFile::open(&src_path).unwrap();

    let src_w = f32v(&src.head.sparse.as_ref().unwrap().delta_cls.weight);
    let src_b = f32v(src.head.sparse.as_ref().unwrap().delta_cls.bias.as_ref().unwrap());
    let row = |vals: &[f32], r: usize| vals[r * d_q..(r + 1) * d_q].to_vec();

    // 1. Reordered same-count classes: false keeps fresh zeros, true permutes rows exactly.
    let reordered = ["bird", "cat", "dog"];
    for match_cls in [false, true] {
        let cfg = FoloV2Config::new("n", 3).unwrap().with_sparse_refine_k(32).with_sparse_refine_layers(1);
        let mut dst = FoloV2Model::with_rng(cfg, &mut Rng::seed(20)).unwrap();
        dst.set_classes(reordered.iter().map(|&s| s.into()).collect()).unwrap();
        let (_, cls_rep) = dst.transfer_from_with_options(&file, false, match_cls).unwrap();
        let sp = dst.head.sparse.as_ref().unwrap();
        let dw = f32v(&sp.delta_cls.weight);
        let db = f32v(sp.delta_cls.bias.as_ref().unwrap());
        if !match_cls {
            assert!(cls_rep.is_none());
            assert!(dw.iter().all(|&v| v == 0.0), "reordered match=false leaked misaligned weights");
            assert!(db.iter().all(|&v| v == 0.0), "reordered match=false leaked misaligned bias");
        } else {
            assert_eq!(cls_rep.unwrap().matched_classes, 3);
            assert_eq!(row(&dw, 0), row(&src_w, 2)); // bird
            assert_eq!(row(&dw, 1), row(&src_w, 0)); // cat
            assert_eq!(row(&dw, 2), row(&src_w, 1)); // dog
            assert_eq!(db, vec![src_b[2], src_b[0], src_b[1]]);
        }
    }

    // 2. Unmatched same-count classes: both false and true stay at fresh zero-init.
    for match_cls in [false, true] {
        let cfg = FoloV2Config::new("n", 3).unwrap().with_sparse_refine_k(32).with_sparse_refine_layers(1);
        let mut dst = FoloV2Model::with_rng(cfg, &mut Rng::seed(21)).unwrap();
        dst.set_classes(["car", "bus", "truck"].map(String::from).to_vec()).unwrap();
        dst.transfer_from_with_options(&file, false, match_cls).unwrap();
        let sp = dst.head.sparse.as_ref().unwrap();
        assert!(f32v(&sp.delta_cls.weight).iter().all(|&v| v == 0.0));
        assert!(f32v(sp.delta_cls.bias.as_ref().unwrap()).iter().all(|&v| v == 0.0));
    }

    // 3. Different-count classes: false stays fresh zero; true copies matched "dog" row only.
    for match_cls in [false, true] {
        let cfg = FoloV2Config::new("n", 2).unwrap().with_sparse_refine_k(32).with_sparse_refine_layers(1);
        let mut dst = FoloV2Model::with_rng(cfg, &mut Rng::seed(22)).unwrap();
        dst.set_classes(["dog", "plane"].map(String::from).to_vec()).unwrap();
        let (_, cls_rep) = dst.transfer_from_with_options(&file, false, match_cls).unwrap();
        let sp = dst.head.sparse.as_ref().unwrap();
        let dw = f32v(&sp.delta_cls.weight);
        let db = f32v(sp.delta_cls.bias.as_ref().unwrap());
        if !match_cls {
            assert!(dw.iter().all(|&v| v == 0.0) && db.iter().all(|&v| v == 0.0));
        } else {
            assert_eq!(cls_rep.unwrap().matched_classes, 1);
            assert_eq!(row(&dw, 0), row(&src_w, 1)); // dog
            assert!(row(&dw, 1).iter().all(|&v| v == 0.0)); // plane (unmatched)
            assert_eq!(db, vec![src_b[1], 0.0]);
        }
    }
}

#[test]
fn sparse_refine_geo_mlp_chunking_parity_and_large_rows() {
    let mut rng = Rng::seed(404);
    let layer = SparseRefineLayer::new(32, 2, &mut Init::new(&mut rng)).unwrap();
    let geo = Tensor::rand_uniform([2, 11, 11, 5], -2.0, 2.0, &mut rng); // 242 rows
    let w_loss = Tensor::randn([2, 2, 11, 11], 0.0, 0.5, &mut rng);

    // Forward + backward exact parity between unchunked and small prime-sized chunks.
    let g_un = geo.detach().requires_grad_();
    let out_un = layer.project_geo_bias_with_chunk(&g_un, 100_000).unwrap();
    let grads_un = out_un.mul(&w_loss).unwrap().sum_all().unwrap().backward().unwrap();

    let g_ch = geo.detach().requires_grad_();
    let out_ch = layer.project_geo_bias_with_chunk(&g_ch, 17).unwrap();
    let grads_ch = out_ch.mul(&w_loss).unwrap().sum_all().unwrap().backward().unwrap();

    assert_tensors_close(&out_ch, &out_un, 1e-6, "chunked geo_bias fwd");
    assert_tensors_close(
        grads_ch.get(&g_ch).unwrap(),
        grads_un.get(&g_un).unwrap(),
        1e-5,
        "chunked geo_rel grad",
    );
    assert_tensors_close(
        grads_ch.get(&layer.geo1.weight).unwrap(),
        grads_un.get(&layer.geo1.weight).unwrap(),
        1e-5,
        "chunked geo1.weight grad",
    );
    assert_tensors_close(
        grads_ch.get(&layer.geo2.weight).unwrap(),
        grads_un.get(&layer.geo2.weight).unwrap(),
        1e-5,
        "chunked geo2.weight grad",
    );

    // Large-row boundary exceeding GEO_MLP_MAX_ROWS (260*260 = 67,600 > 65,520).
    let big_geo = Tensor::rand_uniform([1, 260, 260, 5], -1.0, 1.0, &mut rng);
    assert!(big_geo.dims()[1] * big_geo.dims()[2] > GEO_MLP_MAX_ROWS);
    let big_cpu = {
        let _g = no_grad();
        layer.project_geo_bias_with_chunk(&big_geo, GEO_MLP_MAX_ROWS).unwrap()
    };
    assert_eq!(big_cpu.dims(), [1, 2, 260, 260]);
    assert!(f32v(&big_cpu).iter().all(|v| v.is_finite()));

    if let Some((dev, _)) = hardware_gpu() {
        let mut layer_gpu = SparseRefineLayer::new(32, 2, &mut Init::new(&mut Rng::seed(404))).unwrap();
        layer_gpu.to_device(dev).unwrap();
        let big_gpu = big_geo.to_device(dev).unwrap();
        let _g = no_grad();
        let out_gpu = layer_gpu.project_geo_bias_with_chunk(&big_gpu, GEO_MLP_MAX_ROWS).unwrap();
        assert_eq!(out_gpu.dims(), [1, 2, 260, 260]);
        assert_tensors_close(&out_gpu, &big_cpu, 1e-4, "gpu large chunked geo_bias");
    }
}

#[test]
fn sparse_refine_box_geometry_aspect_ratio_and_dfl_margin() {
    // 1. Verify channel 4 of box_geometry_embedding is true log(w/h), independent of img_h.
    let level_hw = [(4, 4), (2, 2), (1, 1)];
    let strides = [8, 16, 32];
    let anchors_tbl = Tensor::from_vec(build_anchor_table(level_hw, strides), [3, 21]).unwrap();
    let bins = Tensor::from_vec((0..4).map(|r| r as f32).collect(), [1, 1, 4, 1]).unwrap();
    let idx_u32 = Tensor::from_vec(vec![0u32, 5, 16, 20], [1, 4]).unwrap();

    // Anchor 0: (4, 4), s=8. Anchor 5: (12, 12), s=8. Anchor 16: (8, 8), s=16. Anchor 20: (16, 16), s=32.
    // Encode sharp one-hot DFL logits so expected distances equal exact bin integers:
    // - Box 0 (border tiny): l=0, t=0, r=0, b=0 -> raw [4, 4, 4, 4] (w=0, h=0)
    // - Box 1 (wide):        l=1, t=0, r=2, b=1 -> raw [4, 12, 28, 20] (w=24, h=8 -> w/h=3)
    // - Box 2 (narrow):      l=0, t=1, r=0, b=1 -> raw [8, -8, 8, 24] (w=0, h=32)
    // - Box 3 (normal):      l=1, t=1, r=1, b=1 -> raw [-16, -16, 48, 48] (w=64, h=64)
    let specs = [[0, 0, 0, 0], [1, 0, 2, 1], [0, 1, 0, 1], [1, 1, 1, 1]];
    let mut box_data = vec![-20.0f32; 16 * 4];
    for (qi, sides) in specs.iter().enumerate() {
        for (s, &bin) in sides.iter().enumerate() {
            box_data[(s * 4 + bin) * 4 + qi] = 20.0;
        }
    }
    let topk_box = Tensor::from_vec(box_data, [1, 16, 4]).unwrap();

    // Check dfl_margin = 0 aspect ratio on Box 1 (w=24, h=8 on 64x32 image -> log(3), NOT log(24/32)!).
    let b0 = decode_topk_boxes(&topk_box, &anchors_tbl, &idx_u32, &bins, 4, 0, 32.0, 64.0).unwrap();
    let max_cls = Tensor::zeros([1, 4]);
    let iou = Tensor::zeros([1, 4]);
    let geom = box_geometry_embedding(&b0, &max_cls, &iou, 32.0, 64.0).unwrap();
    let gv = f32v(&geom);
    // Query 1 has w=24, h=8 -> log(w/h) = ln(3) ≈ 1.0986123
    assert!((gv[7 + 4] - 3.0f32.ln()).abs() < 1e-4, "expected ln(3), got {}", gv[7 + 4]);

    // Check dfl_margin = 4 matches Xyxy::remove_dfl_margin(4) clamped to [0, 64]x[0, 32] on all 4 boxes!
    let b4 = decode_topk_boxes(&topk_box, &anchors_tbl, &idx_u32, &bins, 4, 4, 32.0, 64.0).unwrap();
    let (x1v, y1v, x2v, y2v, bwv, bhv) =
        (f32v(&b4.x1), f32v(&b4.y1), f32v(&b4.x2), f32v(&b4.y2), f32v(&b4.bw), f32v(&b4.bh));
    let anchor_pts = [(4.0f32, 4.0, 8.0), (12.0, 12.0, 8.0), (8.0, 8.0, 16.0), (16.0, 16.0, 32.0)];
    for (qi, (&sides, &(ax, ay, st))) in specs.iter().zip(&anchor_pts).enumerate() {
        let raw = Xyxy::new(
            ax - sides[0] as f32 * st,
            ay - sides[1] as f32 * st,
            ax + sides[2] as f32 * st,
            ay + sides[3] as f32 * st,
        )
        .remove_dfl_margin(4);
        let want = [
            raw.x1.clamp(0.0, 64.0),
            raw.y1.clamp(0.0, 32.0),
            raw.x2.clamp(0.0, 64.0),
            raw.y2.clamp(0.0, 32.0),
        ];
        assert!((x1v[qi] - want[0]).abs() < 1e-4, "q={qi} x1: {} vs {}", x1v[qi], want[0]);
        assert!((y1v[qi] - want[1]).abs() < 1e-4, "q={qi} y1: {} vs {}", y1v[qi], want[1]);
        assert!((x2v[qi] - want[2]).abs() < 1e-4, "q={qi} x2: {} vs {}", x2v[qi], want[2]);
        assert!((y2v[qi] - want[3]).abs() < 1e-4, "q={qi} y2: {} vs {}", y2v[qi], want[3]);
        assert!(x2v[qi] >= x1v[qi] && y2v[qi] >= y1v[qi] && bwv[qi] >= 1e-3 && bhv[qi] >= 1e-3);
    }

    // End-to-end FoloV2Model with dfl_margin=4 + sparse_refine_k=32 stays finite and propagates dfl_margin.
    let mut cfg = FoloV2Config::new("n", 3).unwrap().with_sparse_refine_k(32).with_sparse_refine_layers(1);
    cfg.dfl_margin = 4;
    let m = FoloV2Model::with_rng(cfg, &mut Rng::seed(7)).unwrap();
    assert_eq!(m.head.sparse.as_ref().unwrap().dfl_margin, 4);
    randomize_sparse(m.head.sparse.as_ref().unwrap(), &mut Rng::seed(8));
    let out = m.forward(&Tensor::rand_uniform([1, 3, 64, 64], 0.0, 1.0, &mut Rng::seed(9))).unwrap();
    assert!(f32v(&out.box_raw).iter().chain(&f32v(&out.cls_raw)).all(|v| v.is_finite()));
}

#[test]
fn sparse_refine_o2o_iou_head_train_eval_alignment() {
    let x = Tensor::rand_uniform([1, 3, 64, 64], 0.0, 1.0, &mut Rng::seed(606));
    for (fdr_loops, fdr_cls_ctx, o2o_detach) in [(0, false, true), (0, false, false), (1, true, true)] {
        let cfg = FoloV2Config::new("n", 4)
            .unwrap()
            .with_head(HeadMode::O2o)
            .with_iou_head(true)
            .with_fdr_loops(fdr_loops)
            .with_fdr_cls_ctx(fdr_cls_ctx)
            .with_sparse_refine_k(32)
            .with_sparse_refine_layers(1);
        let mut m = FoloV2Model::with_rng(cfg, &mut Rng::seed(61)).unwrap();
        randomize_sparse(m.head.sparse.as_ref().unwrap(), &mut Rng::seed(62));
        // Fuse Conv+BN so BN statistics are fixed and train vs eval mode differ strictly in head dispatch.
        m.eval();
        m.fuse().unwrap();
        m.head.o2o_detach = o2o_detach;

        let ev = {
            let _g = no_grad();
            m.forward_head(&x, HeadMode::O2o).unwrap()
        };
        m.train();
        let tr = m.forward(&x).unwrap();
        let (tr_ob, tr_oc) = tr.o2o.as_ref().expect("train o2o outputs");
        assert_tensors_close(
            tr_ob,
            &ev.box_raw,
            1e-5,
            &format!("o2o train vs eval box_raw (fdr={fdr_loops}, ctx={fdr_cls_ctx}, detach={o2o_detach})"),
        );
        assert_tensors_close(
            tr_oc,
            &ev.cls_raw,
            1e-5,
            &format!("o2o train vs eval cls_raw (fdr={fdr_loops}, ctx={fdr_cls_ctx}, detach={o2o_detach})"),
        );
    }
}

#[test]
fn sparse_refine_disable_override_clears_layers_on_transfer() {
    // TrainConfig rejects v2_sparse_refine_layers > 0 when v2_sparse_refine_k is None or Some(0).
    let mut tc = TrainConfig::for_arch("folo2-n");
    tc.v2_sparse_refine_layers = Some(2);
    assert!(tc.validate().is_err());
    tc.v2_sparse_refine_k = Some(0);
    assert!(tc.validate().is_err());

    // Disabling sparse refine via v2_sparse_refine_k = Some(0) during transfer clears source layers cleanly.
    let tmp = TestDir::new("folo-sparse-disable-override");
    let src_cfg = FoloV2Config::new("n", 2).unwrap().with_sparse_refine_k(32).with_sparse_refine_layers(2);
    let mut src = FoloV2Model::with_rng(src_cfg, &mut Rng::seed(3)).unwrap();
    src.set_classes(vec!["circle".into(), "square".into()]).unwrap();
    let src_path = tmp.join("src_sparse.folo");
    src.save(&src_path).unwrap();

    let classes = ["circle", "square"];
    let mut cfg = TrainConfig::for_arch("folo2-n");
    cfg.imgsz = 64;
    cfg.batch = 2;
    cfg.epochs = 1;
    cfg.workers = 0;
    cfg.device = "cpu".into();
    cfg.v2_sparse_refine_k = Some(0);
    cfg.augment = folo_data::augment::AugmentConfig::none();
    assert!(cfg.validate().is_ok());

    let run_dir = tmp.join("run_disable");
    let mut trainer = Trainer::new(
        cfg,
        TrainData {
            train: tiny_synth_dataset(2, &classes, 64, 51),
            val: tiny_synth_dataset(2, &classes, 64, 52),
            classes: classes.iter().map(|&s| s.into()).collect(),
        },
        TrainOptions { run_dir: Some(run_dir.clone()), weights: Some(src_path), ..TrainOptions::default() },
    )
    .unwrap();
    let _ = trainer.run().unwrap();
    let loaded = FoloV2Model::open(run_dir.join("weights/last.folo")).unwrap();
    assert_eq!((loaded.config().sparse_refine_k, loaded.config().sparse_refine_layers), (0, 0));
    assert!(loaded.head.sparse.is_none());

    // Fine-tuning a k=32, layers=2 checkpoint with ONLY v2_sparse_refine_layers=Some(1) inherits k=32 cleanly.
    let mut cfg_layers_only = TrainConfig::for_arch("folo2-n");
    cfg_layers_only.imgsz = 64;
    cfg_layers_only.batch = 2;
    cfg_layers_only.epochs = 1;
    cfg_layers_only.workers = 0;
    cfg_layers_only.device = "cpu".into();
    cfg_layers_only.v2_sparse_refine_layers = Some(1);
    cfg_layers_only.augment = folo_data::augment::AugmentConfig::none();
    let run_inherit = tmp.join("run_inherit");
    let mut trainer_inherit = Trainer::new(
        cfg_layers_only.clone(),
        TrainData {
            train: tiny_synth_dataset(2, &classes, 64, 53),
            val: tiny_synth_dataset(2, &classes, 64, 54),
            classes: classes.iter().map(|&s| s.into()).collect(),
        },
        TrainOptions {
            run_dir: Some(run_inherit.clone()),
            weights: Some(tmp.join("src_sparse.folo")),
            ..TrainOptions::default()
        },
    )
    .unwrap();
    let _ = trainer_inherit.run().unwrap();
    let inherited = FoloV2Model::open(run_inherit.join("weights/last.folo")).unwrap();
    assert_eq!((inherited.config().sparse_refine_k, inherited.config().sparse_refine_layers), (32, 1));

    // Fine-tuning a k=0 checkpoint with ONLY v2_sparse_refine_layers=Some(1) is still rejected after load.
    let mut plain_src = FoloV2Model::with_rng(FoloV2Config::new("n", 2).unwrap(), &mut Rng::seed(4)).unwrap();
    plain_src.set_classes(vec!["circle".into(), "square".into()]).unwrap();
    let plain_path = tmp.join("src_plain.folo");
    plain_src.save(&plain_path).unwrap();
    let err = Trainer::new(
        cfg_layers_only,
        TrainData {
            train: tiny_synth_dataset(2, &classes, 64, 55),
            val: tiny_synth_dataset(2, &classes, 64, 56),
            classes: classes.iter().map(|&s| s.into()).collect(),
        },
        TrainOptions {
            run_dir: Some(tmp.join("run_reject")),
            weights: Some(plain_path),
            ..TrainOptions::default()
        },
    );
    assert!(err.is_err(), "k=0 checkpoint with v2_sparse_refine_layers=1 must fail validation");
}

#[test]
fn sparse_refine_footprint_exact_param_parity_and_activations() {
    for (scale, layers, iou_head, head) in [
        ("n", 0, false, HeadMode::O2m),
        ("n", 2, true, HeadMode::O2m),
        ("s", 2, true, HeadMode::O2o),
        ("l", 2, false, HeadMode::O2m),
    ] {
        let cfg = FoloV2Config::new(scale, 80)
            .unwrap()
            .with_head(head)
            .with_iou_head(iou_head)
            .with_sparse_refine_k(300)
            .with_sparse_refine_layers(layers);
        let m = FoloV2Model::with_rng(cfg.clone(), &mut Rng::seed(1)).unwrap();
        let actual: usize = m.parameters().iter().map(Tensor::numel).sum();

        let mut tc = TrainConfig::for_arch(format!("folo2-{scale}"));
        tc.head = head;
        tc.v2_iou_head = Some(iou_head);
        tc.v2_sparse_refine_k = Some(300);
        tc.v2_sparse_refine_layers = Some(layers);
        let req = AutoBatchRequest::from_train_config(&tc, 80, 100, None, None, None)
            .unwrap()
            .with_model_config(cfg.to_model_config().unwrap());
        let fp = estimate_training_footprint(&req).unwrap();
        assert_eq!(
            fp.model_params, actual,
            "footprint param mismatch for scale={scale} layers={layers} iou={iou_head} head={head:?}"
        );
    }

    // layers == 0 must not charge quadratic K^2 geometry activations; layers == 1 adds quadratic cost.
    let fp_of = |k: usize, layers: usize, head: HeadMode| {
        let cfg = FoloV2Config::new("n", 80)
            .unwrap()
            .with_head(head)
            .with_sparse_refine_k(k)
            .with_sparse_refine_layers(layers);
        let mut tc = TrainConfig::for_arch("folo2-n");
        tc.head = head;
        tc.v2_sparse_refine_k = Some(k);
        tc.v2_sparse_refine_layers = Some(layers);
        let req = AutoBatchRequest::from_train_config(&tc, 80, 100, None, None, None)
            .unwrap()
            .with_model_config(cfg.to_model_config().unwrap());
        estimate_training_footprint(&req).unwrap()
    };
    let fp_l0_k32 = fp_of(32, 0, HeadMode::O2m);
    let fp_l0_k512 = fp_of(512, 0, HeadMode::O2m);
    let fp_l1_k512 = fp_of(512, 1, HeadMode::O2m);
    let fp_l2_o2m = fp_of(300, 2, HeadMode::O2m);
    let fp_l2_o2o = fp_of(300, 2, HeadMode::O2o);
    assert!(fp_l1_k512.per_sample_bytes > fp_l0_k512.per_sample_bytes + 50_000_000);
    assert!(fp_l0_k512.per_sample_bytes - fp_l0_k32.per_sample_bytes < 50_000_000);
    assert!(fp_l2_o2o.per_sample_bytes > fp_l2_o2m.per_sample_bytes);
}

#[test]
fn sparse_refine_optim_groups_zero_layers_and_gpu_plans() {
    let mut rng = Rng::seed(909);

    // 1. StandardGroups::from_module excludes gamma1/gamma2 & LayerNorm weights from WD/Muon.
    let cfg = FoloV2Config::new("n", 4)
        .unwrap()
        .with_iou_head(true)
        .with_sparse_refine_k(32)
        .with_sparse_refine_layers(2);
    let m = FoloV2Model::with_rng(cfg, &mut Rng::seed(91)).unwrap();
    let sp = m.head.sparse.as_ref().unwrap();
    let groups = StandardGroups::from_module(sp);
    let bn_ids: HashSet<_> = groups.bn.iter().map(|(_, t)| t.id()).collect();
    let bias_ids: HashSet<_> = groups.bias.iter().map(|(_, t)| t.id()).collect();
    let decay_ids: HashSet<_> = groups.decay.iter().map(|(_, t)| t.id()).collect();
    assert!(bn_ids.contains(&sp.out_norm.weight.as_ref().unwrap().id()));
    assert!(bias_ids.contains(&sp.out_norm.bias.as_ref().unwrap().id()));
    assert!(decay_ids.contains(&sp.query_proj.weight.id()));
    assert!(decay_ids.contains(&sp.delta_box.weight.id()));
    assert!(decay_ids.contains(&sp.delta_cls.weight.id()));
    for blk in sp.layers.items() {
        assert!(bn_ids.contains(&blk.gamma1.id()), "gamma1 must be in StandardGroups::bn");
        assert!(bn_ids.contains(&blk.gamma2.id()), "gamma2 must be in StandardGroups::bn");
        assert!(bn_ids.contains(&blk.norm1.weight.as_ref().unwrap().id()));
        assert!(bn_ids.contains(&blk.norm2.weight.as_ref().unwrap().id()));
        assert!(decay_ids.contains(&blk.qkv.weight.id()));
        assert!(decay_ids.contains(&blk.geo1.weight.id()));
        assert!(decay_ids.contains(&blk.geo2.weight.id()));
        assert!(blk.geo2.bias.is_none());
    }

    // 2. sparse_refine_k > 0 with sparse_refine_layers == 0 runs forward & backward cleanly.
    let cfg0 = FoloV2Config::new("n", 4).unwrap().with_sparse_refine_k(32).with_sparse_refine_layers(0);
    let m0 = FoloV2Model::with_rng(cfg0, &mut Rng::seed(92)).unwrap();
    assert!(m0.head.sparse.as_ref().unwrap().layers.is_empty());
    randomize_sparse(m0.head.sparse.as_ref().unwrap(), &mut rng);
    let x = Tensor::rand_uniform([1, 3, 64, 64], 0.0, 1.0, &mut rng);
    let out0 = m0.forward(&x).unwrap();
    let g0 = out0
        .box_raw
        .square()
        .unwrap()
        .mean_all()
        .unwrap()
        .add(&out0.cls_raw.square().unwrap().mean_all().unwrap())
        .unwrap()
        .backward()
        .unwrap();
    assert_all_params_finite_nonzero(m0.head.sparse.as_ref().unwrap(), &g0, 1e-10);

    // 3. GPU ForwardPlans without iou_head (F32 + F16 weights).
    let Some((dev, ctx)) = hardware_gpu() else { return };
    let cfg_no_iou = FoloV2Config::new("n", 4)
        .unwrap()
        .with_iou_head(false)
        .with_sparse_refine_k(32)
        .with_sparse_refine_layers(1);
    let cpu_m = FoloV2Model::with_rng(cfg_no_iou, &mut Rng::seed(93)).unwrap();
    randomize_sparse(cpu_m.head.sparse.as_ref().unwrap(), &mut rng);
    let mut gpu_f32 = cpu_m.fused_eval_clone().unwrap();
    gpu_f32.to_device(dev).unwrap();
    gpu_f32.set_forward_plans(true);
    let x_gpu = x.to_device(dev).unwrap();
    {
        let _g = no_grad();
        let p0 = gpu_f32.forward(&x_gpu).unwrap();
        let p1 = gpu_f32.forward(&x_gpu).unwrap();
        let p2 = gpu_f32.forward(&x_gpu).unwrap();
        assert!(p0.iou_raw.is_none());
        assert_eq!(f32v(&p0.box_raw), f32v(&p1.box_raw));
        assert_eq!(f32v(&p1.box_raw), f32v(&p2.box_raw));
        assert!(gpu_f32.plan_replays() >= 1, "no-iou F32 plan refusal={:?}", gpu_f32.plan_refusal());
    }
    if ctx.caps().shader_f16 {
        let mut gpu_f16 = cpu_m.fused_eval_clone().unwrap();
        gpu_f16.to_device(dev).unwrap();
        gpu_f16.to_dtype(DType::F16).unwrap();
        gpu_f16.set_forward_plans(true);
        let x16 = x_gpu.to_dtype(DType::F16).unwrap();
        let _g = no_grad();
        let p0 = gpu_f16.forward(&x16).unwrap();
        let p1 = gpu_f16.forward(&x16).unwrap();
        let p2 = gpu_f16.forward(&x16).unwrap();
        assert_eq!((p0.box_raw.dtype(), p0.cls_raw.dtype()), (DType::F16, DType::F16));
        assert!(f32v(&p0.box_raw).iter().all(|v| v.is_finite()));
        assert_eq!(f32v(&p0.box_raw), f32v(&p1.box_raw));
        assert_eq!(f32v(&p1.box_raw), f32v(&p2.box_raw));
        assert!(gpu_f16.plan_replays() >= 1, "no-iou F16 plan refusal={:?}", gpu_f16.plan_refusal());
    }
}

#[test]
fn sparse_refine_with_vit_backbone() {
    // Config + ModelConfig round-trip for flagship `folo2-l + dinov2_s_reg4 + sparse_refine_k=300`.
    let l_cfg = FoloV2Config::new("l", 80)
        .unwrap()
        .with_vit_backbone(Some("dinov2_s_reg4".into()))
        .with_sparse_refine_k(300)
        .with_sparse_refine_layers(2);
    let l_mc = l_cfg.to_model_config().unwrap();
    assert_eq!(FoloV2Config::from_model_config(&l_mc).unwrap(), l_cfg);

    // Build, forward, step-0 identity, and footprint param parity on compact `folo2-n + vit_t`.
    let base_cfg = FoloV2Config::new("n", 4).unwrap().with_vit_backbone(Some("vit_t".into()));
    let sp_cfg = base_cfg.clone().with_sparse_refine_k(16).with_sparse_refine_layers(1);
    let m_base = FoloV2Model::with_rng(base_cfg, &mut Rng::seed(101)).unwrap();
    let m_sp = FoloV2Model::with_rng(sp_cfg.clone(), &mut Rng::seed(101)).unwrap();
    let x = Tensor::rand_uniform([1, 3, 64, 64], 0.0, 1.0, &mut Rng::seed(102));
    let out_base = m_base.forward(&x).unwrap();
    let out_sp = m_sp.forward(&x).unwrap();
    assert_tensors_close(&out_sp.box_raw, &out_base.box_raw, 1e-6, "vit_t + sparse step-0 box");
    assert_tensors_close(&out_sp.cls_raw, &out_base.cls_raw, 1e-6, "vit_t + sparse step-0 cls");

    let actual_params: usize = m_sp.parameters().iter().map(Tensor::numel).sum();
    let mut tc = TrainConfig::for_arch("folo2-n");
    tc.v2_vit_backbone = Some("vit_t".into());
    tc.v2_sparse_refine_k = Some(16);
    tc.v2_sparse_refine_layers = Some(1);
    let req = AutoBatchRequest::from_train_config(&tc, 4, 100, None, None, None)
        .unwrap()
        .with_model_config(sp_cfg.to_model_config().unwrap());
    let est = estimate_training_footprint(&req).unwrap();
    assert_eq!(est.model_params, actual_params, "vit_t + sparse footprint params must match exactly");
}

#[test]
fn sparse_refine_layer_boxes_shape_validation_and_amp_f16_parity() {
    let mut rng = Rng::seed(111);
    let blk_cpu = SparseRefineLayer::new(64, 2, &mut Init::new(&mut Rng::seed(112))).unwrap();
    let x_c = Tensor::rand_uniform([2, 18, 64], -0.8, 0.8, &mut rng);

    // 1. Mismatched `boxes_xyxy` shapes fail with `Error::Invalid` on CPU and GPU before either path runs.
    let bad_shapes: &[&[usize]] = &[&[2, 1, 4], &[1, 18, 4], &[2, 18, 5], &[2, 18]];
    for &shape in bad_shapes {
        let bad = Tensor::zeros(shape);
        assert!(
            matches!(blk_cpu.forward_with_boxes_and_mask(&x_c, &bad, None), Err(Error::Invalid(_))),
            "CPU expected Error::Invalid for boxes shape {shape:?}"
        );
    }

    let Some((dev, ctx)) = hardware_gpu() else { return };
    let mut blk_check = SparseRefineLayer::new(64, 2, &mut Init::new(&mut Rng::seed(112))).unwrap();
    copy_matching_state(&blk_cpu, &blk_check);
    blk_check.to_device(dev).unwrap();
    let x_check = x_c.to_device(dev).unwrap();
    for &shape in bad_shapes {
        let bad_g = Tensor::zeros(shape).to_device(dev).unwrap();
        assert!(
            matches!(blk_check.forward_with_boxes_and_mask(&x_check, &bad_g, None), Err(Error::Invalid(_))),
            "GPU expected Error::Invalid for boxes shape {shape:?}"
        );
    }

    // 2. Direct GPU parity of `forward_with_boxes_and_mask` (fused `try_sparse_geo_bias`) vs
    //    `forward_with_geo_and_mask` (unfused `pairwise_box_relations_xyxy` + `project_geo_bias_with_chunk`)
    //    under AMP (`with_autocast(true)`) with `GradScaler` AND with native `F16` layer weights.
    let (b, n, d_q, heads) = (2usize, 18usize, 96usize, 6usize); // heads=6 exercises non-multiple-of-4 tail
    let mut bv = Vec::with_capacity(b * n * 4);
    for _ in 0..b * n {
        let x1 = rng.uniform(0.0, 480.0);
        let y1 = rng.uniform(0.0, 480.0);
        bv.extend_from_slice(&[x1, y1, x1 + rng.uniform(4.0, 120.0), y1 + rng.uniform(4.0, 120.0)]);
    }
    let q_c = Tensor::rand_uniform([b, n, d_q], -0.8, 0.8, &mut rng);
    let bx_c = Tensor::from_vec(bv, [b, n, 4]).unwrap();
    let up_c = Tensor::randn([b, n, d_q], 0.0, 0.25, &mut rng);

    let make_pair = |seed: u64, f16_weights: bool| {
        let mut a = SparseRefineLayer::new(d_q, heads, &mut Init::new(&mut Rng::seed(seed))).unwrap();
        {
            let _ng = no_grad();
            copy_uniform(&a.gamma1, -0.25, 0.25, &mut Rng::seed(seed + 1));
            copy_uniform(&a.gamma2, -0.25, 0.25, &mut Rng::seed(seed + 2));
        }
        let mut b_blk = SparseRefineLayer::new(d_q, heads, &mut Init::new(&mut Rng::seed(seed))).unwrap();
        copy_matching_state(&a, &b_blk);
        a.to_device(dev).unwrap();
        b_blk.to_device(dev).unwrap();
        if f16_weights {
            a.to_dtype(DType::F16).unwrap();
            b_blk.to_dtype(DType::F16).unwrap();
        }
        (a, b_blk)
    };

    // 2a. AMP (`with_autocast(true)`) + `GradScaler` (65536x scale): both paths keep geo MLP strictly F32.
    if ctx.caps().shader_f16 {
        let (blk_fus, blk_unf) = make_pair(120, false);
        let (qf, bxf) = (
            q_c.to_device(dev).unwrap().detach().requires_grad_(),
            bx_c.to_device(dev).unwrap().detach().requires_grad_(),
        );
        let (qu, bxu) = (
            q_c.to_device(dev).unwrap().detach().requires_grad_(),
            bx_c.to_device(dev).unwrap().detach().requires_grad_(),
        );
        let up_g = up_c.to_device(dev).unwrap();
        let scaler = GradScaler::new();
        let scale = scaler.scale() as f32;

        let (yf, gf) = with_autocast(true, || {
            let y = blk_fus.forward_with_boxes_and_mask(&qf, &bxf, None).unwrap();
            let loss = y.mul(&up_g).unwrap().sum_all().unwrap().mul_scalar(scale).unwrap();
            let g = loss.backward().unwrap();
            (y, g)
        });
        let (yu, gu) = with_autocast(true, || {
            let geo_rel = with_autocast(false, || pairwise_box_relations_xyxy(&bxu)).unwrap();
            let y = blk_unf.forward_with_geo_and_mask(&qu, &geo_rel, None).unwrap();
            let loss = y.mul(&up_g).unwrap().sum_all().unwrap().mul_scalar(scale).unwrap();
            let g = loss.backward().unwrap();
            (y, g)
        });
        assert_eq!((yf.dtype(), yu.dtype()), (DType::F32, DType::F32));
        assert_tensors_close(&yf, &yu, 5e-4, "amp fwd");

        let mut f_grads: Vec<Tensor> = vec![gf.get(&qf).unwrap().clone(), gf.get(&bxf).unwrap().clone()];
        let mut u_grads: Vec<Tensor> = vec![gu.get(&qu).unwrap().clone(), gu.get(&bxu).unwrap().clone()];
        let names: Vec<String> = blk_fus
            .named_parameters()
            .into_iter()
            .zip(blk_unf.named_parameters())
            .map(|((name, pf), (_, pu))| {
                f_grads.push(gf.get(&pf).unwrap().clone());
                u_grads.push(gu.get(&pu).unwrap().clone());
                name
            })
            .collect();
        let f_refs: Vec<&Tensor> = f_grads.iter().collect();
        let u_refs: Vec<&Tensor> = u_grads.iter().collect();
        assert!(unscale_(&f_refs, scaler.inv_scale()).unwrap(), "fused AMP grads overflowed");
        assert!(unscale_(&u_refs, scaler.inv_scale()).unwrap(), "unfused AMP grads overflowed");
        assert_tensors_close(&f_grads[0], &u_grads[0], 2e-3, "amp dq");
        assert_tensors_close(&f_grads[1], &u_grads[1], 2e-3, "amp dboxes");
        for (idx, name) in names.iter().enumerate() {
            assert_tensors_close(&f_grads[idx + 2], &u_grads[idx + 2], 5e-3, &format!("amp {name}"));
        }

        // 2b. Native F16 layer weights (no autocast): fused and unfused agree on forward & grads.
        let (blk_fus16, blk_unf16) = make_pair(130, true);
        let (qf16, bxf16) = (
            q_c.to_device(dev).unwrap().detach().requires_grad_(),
            bx_c.to_device(dev).unwrap().detach().requires_grad_(),
        );
        let (qu16, bxu16) = (
            q_c.to_device(dev).unwrap().detach().requires_grad_(),
            bx_c.to_device(dev).unwrap().detach().requires_grad_(),
        );
        let yf16 = blk_fus16.forward_with_boxes_and_mask(&qf16, &bxf16, None).unwrap();
        let gf16 = yf16.backward_with(&up_g).unwrap();
        let geo16 = pairwise_box_relations_xyxy(&bxu16).unwrap();
        let yu16 = blk_unf16.forward_with_geo_and_mask(&qu16, &geo16, None).unwrap();
        let gu16 = yu16.backward_with(&up_g).unwrap();
        assert_eq!((yf16.dtype(), yu16.dtype()), (DType::F32, DType::F32));
        assert_tensors_close(&yf16, &yu16, 1e-3, "f16-weights fwd");
        assert_tensors_close(gf16.get(&qf16).unwrap(), gu16.get(&qu16).unwrap(), 3e-3, "f16-weights dq");
        assert_tensors_close(
            gf16.get(&bxf16).unwrap(),
            gu16.get(&bxu16).unwrap(),
            3e-3,
            "f16-weights dboxes",
        );
        for ((name, pf), (_, pu)) in
            blk_fus16.named_parameters().into_iter().zip(blk_unf16.named_parameters())
        {
            assert_eq!(gf16.get(&pf).unwrap().dtype(), DType::F16, "f16-weights {name} grad dtype");
            assert_tensors_close(
                gf16.get(&pf).unwrap(),
                gu16.get(&pu).unwrap(),
                5e-2,
                &format!("f16-weights {name}"),
            );
        }
    }
    assert!(ctx.kernels_without_registry().is_empty());
}
