//! Deterministic integration tests for opt-in `dfl_margin` and sub-stride assignment/loss
//! controls (`stal_min_px`, `min_box_size`, `Vfl`, `Qfl`, `mal_gamma`, `subcell_weight`,
//! `dfl_margin` serde/checkpoint round-trip, and `omni -> omni` / `vision -> omni` transfer guards).

use folo_data::{BBox, Dataset, InMemoryDataset, Sample, Split};
use folo_nn::io::FoloFile;
use folo_vision::loss::{ClsLossKind, ImageTargets, LossConfig, assign_batch};
use folo_vision::model::v2::{FoloV2Config, FoloV2Model};

use crate::prelude::*;
use crate::{common, set_fields, *};

fn sub_stride_ds(count: usize) -> Arc<dyn Dataset> {
    let samples = (0..count)
        .map(|i| {
            let (x0, y0, cls) = ((2 + (i * 5) % 24) as i64, (2 + (i * 7) % 24) as i64, (i % 2) as u32);
            let mut image = Image::new(32, 32, [24, 24, 24]);
            image.fill_rect(x0, y0, x0 + 4, y0 + 4, if cls == 0 { [240, 40, 40] } else { [40, 240, 40] });
            Sample {
                image,
                boxes: vec![BBox::new(
                    cls,
                    (x0 as f32 + 2.0) / 32.0,
                    (y0 as f32 + 2.0) / 32.0,
                    4.0 / 32.0,
                    4.0 / 32.0,
                )],
                weights: None,
            }
        })
        .collect();
    Arc::new(InMemoryDataset { samples, classes: vec!["dot_r".into(), "dot_g".into()], split: Split::Train })
}

#[test]
fn dfl_margin_config_checkpoint_and_transfer_guards() {
    let base = tiny_disc_cfg([32, 32], 2, 2, 4).with_class_names(vec!["dot_r".into(), "dot_g".into()]);
    let m4 = base.clone().with_dfl_margin(4);
    assert!(
        !base.same_architecture(&m4) && base.clone().with_dfl_margin(MAX_DFL_MARGIN + 1).validate().is_err()
    );
    assert_json_omits_and_roundtrips(&base, &["dfl_margin"]);

    let dir = TestDir::new("omni-dfl-margin");
    let ds = sub_stride_ds(2);
    for (tag, cfg, expect_key) in [("m0", &base, false), ("m4", &m4, true)] {
        let m = new_model(cfg.clone(), 41);
        let wpath = dir.join(format!("{tag}.folo"));
        save_omni_weights(
            &wpath,
            &m,
            &OmniWeightsMeta::new(cfg.clone(), OdeSolver::Euler, 2, None).unwrap(),
            None,
        )
        .unwrap();
        assert_eq!(
            FoloFile::open(&wpath)
                .unwrap()
                .as_custom_metadata()
                .unwrap()
                .config
                .to_string()
                .contains("dfl_margin"),
            expect_key
        );
        let (loaded_m, loaded_meta) = load_omni_weights(&wpath).unwrap();
        assert_eq!(
            (loaded_meta.model.dfl_margin, loaded_m.detect_head.dfl_margin),
            (cfg.dfl_margin, cfg.dfl_margin)
        );
        let run_dir = TestDir::new(&format!("omni-dfl-run-{tag}"));
        let tcfg = vision_cfg(1, 2, 42);
        new_vision_tr(cfg.clone(), 43, ds.clone(), None, tcfg.clone(), Some(&run_dir))
            .unwrap()
            .run(None, None)
            .unwrap();
        let resumed = resume_vis_cfg(
            run_dir.join("weights/last.folo"),
            OmniTrainConfig { epochs: 2, ..tcfg },
            ds.clone(),
            None,
            Some(&run_dir),
        );
        assert_eq!(resumed.model().detect_head.dfl_margin, cfg.dfl_margin);
    }

    let cfg_m0 = tiny_disc_cfg([32, 32], 2, 2, 4).with_iou_head(true).with_dfl_margin(0);
    let cfg_m4 = cfg_m0.clone().with_dfl_margin(4);
    let (p_omni_m0, p_omni_m4) = (dir.join("omni_m0.folo"), dir.join("omni_m4.folo"));
    save_omni_euler(&p_omni_m0, &new_model(cfg_m0.clone(), 101), 1);
    save_omni_euler(&p_omni_m4, &new_model(cfg_m4.clone(), 102), 1);
    let check_transfer =
        |src_path: &std::path::Path, dst_cfg: &OmniModelConfig, should_match: bool, omni: bool| {
            let dst = new_model(dst_cfg.clone(), 103);
            let before = tensor_bits_map(&dst);
            let rep = transfer_from_world_or_vision(&dst, src_path).unwrap();
            let after = tensor_bits_map(&dst);
            assert!(rep.loaded_names.iter().any(|n| n == "detect_head.cls.p3.out.weight"));
            for lvl in ["p3", "p4", "p5"] {
                for slot in ["out", "iou_out"] {
                    for part in ["weight", "bias"] {
                        let name = format!("detect_head.box.{lvl}.{slot}.{part}");
                        assert_eq!(rep.loaded_names.iter().any(|n| n == &name), should_match, "{name}");
                        if !should_match {
                            assert!(
                                (!omni || rep.skipped_names.iter().any(|n| n == &name))
                                    && after[&name] == before[&name]
                            );
                        }
                    }
                }
            }
        };
    for (p, dst, m) in [(&p_omni_m0, &cfg_m4, false), (&p_omni_m4, &cfg_m4, true)] {
        check_transfer(p, dst, m, true);
    }
    let save_v2 = |margin: u32, seed: u64, fname: &str| {
        let mut c = FoloV2Config::new("n", 4).unwrap().with_iou_head(true);
        c.dfl_margin = margin;
        let m = FoloV2Model::with_rng(c, &mut Rng::seed(seed)).unwrap();
        let p = dir.join(fname);
        m.save(&p).unwrap();
        (m, p)
    };
    let (v2_m0, p_v2_m0) = save_v2(0, 201, "v2_m0.folo");
    let (_, p_v2_m4) = save_v2(4, 202, "v2_m4.folo");
    let omni_nano_m4 = OmniModelConfig::new(OmniScale::Nano, [32, 32], 4, 2, disc_act(4))
        .with_class_names(v2_m0.metadata().unwrap().classes)
        .with_iou_head(true)
        .with_dfl_margin(4);
    for (p, m) in [(&p_v2_m0, false), (&p_v2_m4, true)] {
        check_transfer(p, &omni_nano_m4, m, false);
    }
}

#[test]
fn stal_min_px_lifts_sub_stride_target_on_cpu_and_gpu() {
    let cfg = tiny_disc_cfg([32, 32], 2, 2, 4).with_reg_max(4).with_iou_head(true);
    let model = new_model(cfg.clone(), 301);
    let x = randn([1, 3, 32, 32], 0.5, &mut Rng::seed(302));
    let starved_targets =
        vec![ImageTargets { boxes: vec![Xyxy::new(5.0, 5.0, 7.0, 7.0)], labels: vec![0], weights: None }];
    let starved_norm = [[0.0f32, 0.0, 6.0 / 32.0, 6.0 / 32.0, 2.0 / 32.0, 2.0 / 32.0]];

    let (head_eval, _, _) = {
        let _ng = no_grad();
        model.forward_vision(&x).unwrap()
    };
    for (stal_px, expect_empty) in [(0.0f32, true), (16.0, false)] {
        let mut lcfg = LossConfig { reg_max: cfg.reg_max, ..LossConfig::default() };
        (lcfg.tal.min_box_size, lcfg.tal.stal_min_px) = (0.0, stal_px);
        assert_eq!(
            assign_batch(&head_eval.box_raw, &head_eval.cls_raw, &head_eval.anchors, &starved_targets, &lcfg)
                .unwrap()
                .anchor
                .is_empty(),
            expect_empty
        );
    }

    let obj = OmniObjective::new(set_fields!(OmniObjectiveConfig::default();
        loss_cfg.reg_max = cfg.reg_max, loss_cfg.tal.min_box_size = 0.0, loss_cfg.tal.stal_min_px = 16.0,
    ))
    .unwrap();
    let head_params = [
        "detect_head.box.p3.out.weight",
        "detect_head.box.p3.iou_out.weight",
        "detect_head.cls.p3.out.weight",
    ];
    let loss_cpu = obj.compute_vision_only_step(&model, &x, &starved_norm).unwrap();
    let cv = loss_cpu.values();
    assert!(cv.is_finite() && cv.det > 0.0);
    assert_param_grads_nonzero(&model, &loss_cpu.total.backward().unwrap(), &head_params, 1e-7);

    let Some(gpu_dev) = common::gpu() else { return };
    let mut model_g = clone_w(&model);
    model_g.to_device(gpu_dev).unwrap();
    let loss_gpu =
        obj.compute_vision_only_step(&model_g, &x.to_device(gpu_dev).unwrap(), &starved_norm).unwrap();
    let gv = loss_gpu.values();
    assert!(
        gv.is_finite() && (cv.det - gv.det).abs() <= 2e-3 + 1e-3 * cv.det.abs(),
        "CPU {} vs GPU {}",
        cv.det,
        gv.det
    );
    assert_param_grads_nonzero(&model_g, &loss_gpu.total.backward().unwrap(), &head_params, 1e-7);
}

#[test]
fn cls_losses_vfl_qfl_mal_and_sub_stride_training_convergence() {
    let ds = sub_stride_ds(4);
    let mcfg = tiny_disc_cfg([32, 32], 2, 2, 4)
        .with_class_names(vec!["dot_r".into(), "dot_g".into()])
        .with_reg_max(4)
        .with_iou_head(true)
        .with_dfl_margin(4);
    for (tag, cls_loss, mal_gamma) in
        [("vfl", ClsLossKind::Vfl, 0.0f32), ("qfl", ClsLossKind::Qfl, 0.0), ("mal", ClsLossKind::Bce, 1.5)]
    {
        let obj_cfg = set_fields!(OmniObjectiveConfig::default();
            subcell_weight = 0.25, iou_loss_weight = 0.25, loss_cfg.reg_max = mcfg.reg_max,
            loss_cfg.cls_loss = cls_loss, loss_cfg.mal_gamma = mal_gamma,
            loss_cfg.tal.stal_min_px = 16.0, loss_cfg.tal.min_box_size = 0.0,
        );
        obj_cfg.validate().unwrap();
        let sum = new_vision_tr(
            mcfg.clone(),
            402,
            ds.clone(),
            None,
            set_fields!(vision_cfg(5, 4, 401); lr0 = 3e-3, objective = obj_cfg),
            None,
        )
        .unwrap()
        .run(None, None)
        .unwrap();
        assert!(sum.epoch_reports.len() == 5 && sum.epoch_reports.iter().all(|r| r.train_loss.is_finite()));
        assert!(sum.epoch_reports[4].train_loss.total < sum.epoch_reports[0].train_loss.total, "{tag}");
    }
}
