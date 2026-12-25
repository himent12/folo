//! Deterministic integration tests for opt-in `dfl_margin` and sub-stride assignment/loss
//! controls (`stal_min_px`, `min_box_size`, `Vfl`, `Qfl`, `mal_gamma`, `subcell_weight`,
//! `dfl_margin` serde/checkpoint round-trip, and `omni -> omni` / `vision -> omni` transfer guards).

use std::collections::BTreeMap;
use std::sync::Arc;

use folo_api::OmniTrainMode;
use folo_core::rng::Rng;
use folo_core::{Device, Tensor, no_grad};
use folo_data::{BBox, Dataset, Image, Sample, Split};
use folo_nn::Module;
use folo_nn::io::FoloFile;
use folo_omni::{
    FoloOmniModel, MAX_DFL_MARGIN, OmniModelConfig, OmniObjective, OmniObjectiveConfig, OmniScale,
    OmniTrainConfig, OmniTrainer, OmniWeightsMeta, load_omni_weights, save_omni_weights,
    transfer_from_world_or_vision,
};
use folo_test_support::TestDir;
use folo_vision::boxes::Xyxy;
use folo_vision::loss::{ClsLossKind, ImageTargets, LossConfig, assign_batch};
use folo_vision::model::v2::{FoloV2Config, FoloV2Model};
use folo_world::{OdeSolver, WorldActionConfig};

use super::{assert_grad_nonzero, common, new_model, new_vision_tr, tiny_disc_cfg};

const BOX_MARGIN_HEAD_NAMES: [&str; 12] = [
    "detect_head.box.p3.out.weight",
    "detect_head.box.p3.out.bias",
    "detect_head.box.p3.iou_out.weight",
    "detect_head.box.p3.iou_out.bias",
    "detect_head.box.p4.out.weight",
    "detect_head.box.p4.out.bias",
    "detect_head.box.p4.iou_out.weight",
    "detect_head.box.p4.iou_out.bias",
    "detect_head.box.p5.out.weight",
    "detect_head.box.p5.out.bias",
    "detect_head.box.p5.iou_out.weight",
    "detect_head.box.p5.iou_out.bias",
];

fn tensor_bits_map(m: &FoloOmniModel) -> BTreeMap<String, Vec<u32>> {
    m.named_tensors()
        .into_iter()
        .map(|nt| {
            let v: Vec<u32> = common::to_cpu_f32(&nt.tensor).into_iter().map(f32::to_bits).collect();
            (nt.name, v)
        })
        .collect()
}

struct TinySubStrideDataset {
    classes: Vec<String>,
    samples: Vec<Sample>,
}

impl TinySubStrideDataset {
    fn new(count: usize) -> Self {
        let mut samples = Vec::with_capacity(count);
        for i in 0..count {
            let mut data = vec![24u8; 32 * 32 * 3];
            // Place a 4x4 bright square at distinct sub-stride coordinates (including near border).
            let x0 = (2 + (i * 5) % 24) as u32;
            let y0 = (2 + (i * 7) % 24) as u32;
            let cls = (i % 2) as u32;
            let color = if cls == 0 { [240u8, 40, 40] } else { [40, 240, 40] };
            for y in y0..(y0 + 4) {
                for x in x0..(x0 + 4) {
                    let off = ((y * 32 + x) * 3) as usize;
                    data[off..off + 3].copy_from_slice(&color);
                }
            }
            let cx = (x0 as f32 + 2.0) / 32.0;
            let cy = (y0 as f32 + 2.0) / 32.0;
            let w = 4.0 / 32.0;
            let h = 4.0 / 32.0;
            samples.push(Sample {
                image: Image { width: 32, height: 32, data },
                boxes: vec![BBox::new(cls, cx, cy, w, h)],
                weights: None,
            });
        }
        Self { classes: vec!["dot_r".into(), "dot_g".into()], samples }
    }
}

impl Dataset for TinySubStrideDataset {
    fn len(&self) -> usize {
        self.samples.len()
    }
    fn get(&self, index: usize) -> folo_data::Result<Sample> {
        Ok(self.samples[index].clone())
    }
    fn boxes(&self, index: usize) -> &[BBox] {
        &self.samples[index].boxes
    }
    fn split(&self) -> Split {
        Split::Train
    }
    fn class_names(&self) -> &[String] {
        &self.classes
    }
}

#[test]
fn dfl_margin_config_serde_and_checkpoint_round_trip() {
    let base = tiny_disc_cfg([32, 32], 2, 2, 4).with_class_names(vec!["dot_r".into(), "dot_g".into()]);
    assert_eq!(base.dfl_margin, 0);
    for m in 0..=MAX_DFL_MARGIN {
        base.clone().with_dfl_margin(m).validate().unwrap();
    }
    assert!(base.clone().with_dfl_margin(MAX_DFL_MARGIN + 1).validate().is_err());

    let m4 = base.clone().with_dfl_margin(4);
    assert!(!base.same_architecture(&m4));
    assert!(m4.same_architecture(&m4.clone()));

    // `dfl_margin == 0` omits the key (100% bit-identical to legacy metadata); `4` preserves it.
    let j0 = serde_json::to_string(&base).unwrap();
    assert!(!j0.contains("dfl_margin"), "dfl_margin=0 must omit field from JSON: {j0}");
    let legacy_loaded: OmniModelConfig = serde_json::from_str(&j0).unwrap();
    assert_eq!(legacy_loaded, base);

    let j4 = serde_json::to_string(&m4).unwrap();
    assert!(j4.contains("\"dfl_margin\":4"), "dfl_margin=4 must serialize field: {j4}");
    assert_eq!(serde_json::from_str::<OmniModelConfig>(&j4).unwrap(), m4);

    // Full `.folo` weights & checkpoint round-trip for both `0` and `4`.
    let dir = TestDir::new("omni-dfl-margin-ckpt");
    let ds = Arc::new(TinySubStrideDataset::new(2));
    for (tag, cfg, expect_key) in [("m0", base, false), ("m4", m4, true)] {
        let m = new_model(cfg.clone(), 41);
        assert_eq!(m.detect_head.dfl_margin, cfg.dfl_margin);
        let wpath = dir.join(format!("{tag}.folo"));
        let meta = OmniWeightsMeta::new(cfg.clone(), OdeSolver::Euler, 2, None).unwrap();
        save_omni_weights(&wpath, &m, &meta, None).unwrap();

        let opened = FoloFile::open(&wpath).unwrap();
        let raw_cfg = opened.as_custom_metadata().unwrap().config.to_string();
        assert_eq!(raw_cfg.contains("dfl_margin"), expect_key, "{tag}: raw config={raw_cfg}");
        let (loaded_m, loaded_meta) = load_omni_weights(&wpath).unwrap();
        assert_eq!(loaded_meta.model.dfl_margin, cfg.dfl_margin);
        assert_eq!(loaded_m.detect_head.dfl_margin, cfg.dfl_margin);

        let run_dir = TestDir::new(&format!("omni-dfl-ckpt-run-{tag}"));
        let tcfg = OmniTrainConfig {
            mode: OmniTrainMode::VisionOnly,
            epochs: 1,
            batch_size: 2,
            lr0: 1e-3,
            warmup_epochs: 0.0,
            use_ema: false,
            val_every: 0,
            seed: 42,
            device: Device::Cpu,
            ..OmniTrainConfig::default()
        };
        let mut tr = new_vision_tr(cfg.clone(), 43, ds.clone(), None, tcfg.clone(), Some(&run_dir)).unwrap();
        tr.run(None, None).unwrap();
        let ckpt = run_dir.join("weights/last.folo");
        let resumed = OmniTrainer::resume_vision_with_config(
            &ckpt,
            OmniTrainConfig { epochs: 2, ..tcfg },
            ds.clone(),
            None,
            Some(run_dir.path().to_path_buf()),
        )
        .unwrap();
        assert_eq!(resumed.model().config().dfl_margin, cfg.dfl_margin);
        assert_eq!(resumed.model().detect_head.dfl_margin, cfg.dfl_margin);
    }
}

#[test]
fn dfl_margin_transfer_guards_omni_and_vision() {
    let dir = TestDir::new("omni-dfl-margin-transfer");

    // 1. `omni -> omni` transfer guards on `dfl_margin` mismatch (0 -> 4 and 4 -> 0) vs match (4 -> 4).
    let cfg_m0 = tiny_disc_cfg([32, 32], 2, 2, 4).with_iou_head(true).with_dfl_margin(0);
    let cfg_m4 = cfg_m0.clone().with_dfl_margin(4);
    let src_m0 = new_model(cfg_m0.clone(), 101);
    let src_m4 = new_model(cfg_m4.clone(), 102);
    let p_omni_m0 = dir.join("omni_m0.folo");
    let p_omni_m4 = dir.join("omni_m4.folo");
    save_omni_weights(
        &p_omni_m0,
        &src_m0,
        &OmniWeightsMeta::new(cfg_m0.clone(), OdeSolver::Euler, 1, None).unwrap(),
        None,
    )
    .unwrap();
    save_omni_weights(
        &p_omni_m4,
        &src_m4,
        &OmniWeightsMeta::new(cfg_m4.clone(), OdeSolver::Euler, 1, None).unwrap(),
        None,
    )
    .unwrap();

    for (src_path, dst_cfg, should_match) in
        [(&p_omni_m0, &cfg_m4, false), (&p_omni_m4, &cfg_m0, false), (&p_omni_m4, &cfg_m4, true)]
    {
        let dst = new_model(dst_cfg.clone(), 103);
        let before = tensor_bits_map(&dst);
        let rep = transfer_from_world_or_vision(&dst, src_path).unwrap();
        let after = tensor_bits_map(&dst);
        // Non-output box convs & cls heads ALWAYS transfer regardless of `dfl_margin`.
        assert!(rep.loaded_names.iter().any(|n| n == "detect_head.box.p3.conv0.conv.weight"));
        assert!(rep.loaded_names.iter().any(|n| n == "detect_head.cls.p3.out.weight"));
        for name in BOX_MARGIN_HEAD_NAMES {
            if should_match {
                assert!(
                    rep.loaded_names.iter().any(|n| n == name),
                    "matching dfl_margin must transfer `{name}`"
                );
            } else {
                assert!(
                    rep.skipped_names.iter().any(|n| n == name),
                    "mismatched dfl_margin must record `{name}` in skipped_names"
                );
                assert!(
                    !rep.loaded_names.iter().any(|n| n == name),
                    "mismatched dfl_margin must not load `{name}`"
                );
                assert_eq!(after[name], before[name], "skipped `{name}` must keep fresh prior bits");
            }
        }
    }

    // 2. `vision -> omni` (`FoloV2Model` with `iou_head=true`) guards BOTH `box.*.out.*` AND `box.*.iou_out.*`.
    let mk_v2_cfg = |margin: u32| {
        let mut c = FoloV2Config::new("n", 4).unwrap().with_iou_head(true);
        c.dfl_margin = margin;
        c
    };
    let v2_m0 = FoloV2Model::with_rng(mk_v2_cfg(0), &mut Rng::seed(201)).unwrap();
    let v2_m4 = FoloV2Model::with_rng(mk_v2_cfg(4), &mut Rng::seed(202)).unwrap();
    let p_v2_m0 = dir.join("v2_m0.folo");
    let p_v2_m4 = dir.join("v2_m4.folo");
    v2_m0.save(&p_v2_m0).unwrap();
    v2_m4.save(&p_v2_m4).unwrap();

    let classes = v2_m0.metadata().unwrap().classes;
    let omni_nano_m0 =
        OmniModelConfig::new(OmniScale::Nano, [32, 32], 4, 2, WorldActionConfig::Discrete { num_actions: 4 })
            .with_class_names(classes)
            .with_iou_head(true)
            .with_dfl_margin(0);
    let omni_nano_m4 = omni_nano_m0.clone().with_dfl_margin(4);

    for (src_path, dst_cfg, should_match) in [
        (&p_v2_m0, &omni_nano_m0, true),
        (&p_v2_m0, &omni_nano_m4, false),
        (&p_v2_m4, &omni_nano_m0, false),
        (&p_v2_m4, &omni_nano_m4, true),
    ] {
        let dst = new_model(dst_cfg.clone(), 203);
        let before = tensor_bits_map(&dst);
        let rep = transfer_from_world_or_vision(&dst, src_path).unwrap();
        let after = tensor_bits_map(&dst);
        assert!(rep.loaded_names.iter().any(|n| n == "detect_head.box.p3.conv1.conv.weight"));
        assert!(rep.loaded_names.iter().any(|n| n == "detect_head.cls.p3.out.weight"));
        for name in BOX_MARGIN_HEAD_NAMES {
            if should_match {
                assert!(
                    rep.loaded_names.iter().any(|n| n == name),
                    "vision->omni matching dfl_margin must transfer `{name}`"
                );
            } else {
                assert!(
                    !rep.loaded_names.iter().any(|n| n == name),
                    "vision->omni mismatched dfl_margin must skip `{name}`"
                );
                assert_eq!(after[name], before[name], "vision->omni skipped `{name}` must keep fresh prior");
            }
        }
    }
}

#[test]
fn stal_min_px_lifts_sub_stride_target_on_cpu_and_gpu() {
    let cfg = tiny_disc_cfg([32, 32], 2, 2, 4).with_reg_max(4).with_iou_head(true);
    let model = new_model(cfg.clone(), 301);
    let x = Tensor::randn([1, 3, 32, 32], 0.0, 0.5, &mut Rng::seed(302));
    // 2x2 box centered at (6, 6): strictly between P3 (4, 12), P4 (8, 24), and P5 (16) centers.
    let starved_targets =
        vec![ImageTargets { boxes: vec![Xyxy::new(5.0, 5.0, 7.0, 7.0)], labels: vec![0], weights: None }];
    let starved_norm = [[0.0f32, 0.0, 6.0 / 32.0, 6.0 / 32.0, 2.0 / 32.0, 2.0 / 32.0]];

    // Verify assignment starvation with `stal_min_px = 0.0` vs lifting with `stal_min_px = 16.0`.
    let (head_eval, _, _) = {
        let _ng = no_grad();
        model.forward_vision(&x).unwrap()
    };
    let mut cfg_off = LossConfig { reg_max: cfg.reg_max, ..LossConfig::default() };
    cfg_off.tal.min_box_size = 0.0;
    cfg_off.tal.stal_min_px = 0.0;
    let asg_off =
        assign_batch(&head_eval.box_raw, &head_eval.cls_raw, &head_eval.anchors, &starved_targets, &cfg_off)
            .unwrap();
    assert_eq!(asg_off.anchor.len(), 0, "2x2 box between anchor centers must starve without STAL");

    let mut cfg_on = cfg_off;
    cfg_on.tal.stal_min_px = 16.0;
    let asg_on =
        assign_batch(&head_eval.box_raw, &head_eval.cls_raw, &head_eval.anchors, &starved_targets, &cfg_on)
            .unwrap();
    assert!(
        !asg_on.anchor.is_empty(),
        "stal_min_px=16.0 must lift starved sub-stride target into positive assignment"
    );

    let mut obj_cfg = OmniObjectiveConfig::default();
    obj_cfg.loss_cfg.reg_max = cfg.reg_max;
    obj_cfg.loss_cfg.tal.min_box_size = 0.0;
    obj_cfg.loss_cfg.tal.stal_min_px = 16.0;
    let obj = OmniObjective::new(obj_cfg).unwrap();

    let loss_cpu = obj.compute_vision_only_step(&model, &x, &starved_norm).unwrap();
    let cv = loss_cpu.values();
    assert!(cv.is_finite() && cv.det > 0.0);
    let grads_cpu = loss_cpu.total.backward().unwrap();
    for pname in [
        "detect_head.box.p3.out.weight",
        "detect_head.box.p3.iou_out.weight",
        "detect_head.cls.p3.out.weight",
    ] {
        let p = model.named_parameters().into_iter().find(|(n, _)| n == pname).unwrap().1;
        assert_grad_nonzero(&grads_cpu, &p, 1e-7, pname);
    }

    // GPU clean host-assigner fallback + GPU differentiable loss parity & finite gradients.
    let Some(gpu_dev) = common::gpu() else { return };
    let mut model_g = model.clone_weights().unwrap();
    model_g.to_device(gpu_dev).unwrap();
    let x_g = x.to_device(gpu_dev).unwrap();
    let loss_gpu = obj.compute_vision_only_step(&model_g, &x_g, &starved_norm).unwrap();
    let gv = loss_gpu.values();
    assert!(gv.is_finite());
    assert!(
        (cv.det - gv.det).abs() <= 2e-3 + 1e-3 * cv.det.abs(),
        "STAL CPU det {} vs GPU fallback det {}",
        cv.det,
        gv.det
    );
    let grads_gpu = loss_gpu.total.backward().unwrap();
    for pname in [
        "detect_head.box.p3.out.weight",
        "detect_head.box.p3.iou_out.weight",
        "detect_head.cls.p3.out.weight",
    ] {
        let p = model_g.named_parameters().into_iter().find(|(n, _)| n == pname).unwrap().1;
        let g = grads_gpu.get(&p).unwrap().to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap();
        assert!(
            g.iter().all(|v| v.is_finite()) && g.iter().any(|v| v.abs() > 1e-7),
            "GPU STAL grad `{pname}`"
        );
    }
}

#[test]
fn cls_losses_vfl_qfl_mal_and_sub_stride_training_convergence() {
    // 1. Validate objective config rejects invalid loss combinations.
    let mut bad_combo = OmniObjectiveConfig::default();
    bad_combo.loss_cfg.cls_loss = ClsLossKind::Vfl;
    bad_combo.loss_cfg.mal_gamma = 1.0;
    assert!(bad_combo.validate().is_err());
    // Legacy checkpoints saved with finite negative `min_box_size` (disabling candidate widening)
    // stay resumable through the Rust API while non-finite values are rejected.
    let mut legacy_min_box = OmniObjectiveConfig::default();
    legacy_min_box.loss_cfg.tal.min_box_size = -1.0;
    assert!(legacy_min_box.validate().is_ok());
    let mut bad_min_box = OmniObjectiveConfig::default();
    bad_min_box.loss_cfg.tal.min_box_size = f32::NAN;
    assert!(bad_min_box.validate().is_err());
    bad_min_box.loss_cfg.tal.min_box_size = f32::NEG_INFINITY;
    assert!(bad_min_box.validate().is_err());
    let mut bad_qfl = OmniObjectiveConfig::default();
    bad_qfl.loss_cfg.qfl_beta = 0.5;
    assert!(bad_qfl.validate().is_err());

    // 2. Finite gradients and multi-epoch convergence on tiny synthetic sub-stride data.
    let ds: Arc<dyn Dataset> = Arc::new(TinySubStrideDataset::new(4));
    let mcfg = tiny_disc_cfg([32, 32], 2, 2, 4)
        .with_class_names(vec!["dot_r".into(), "dot_g".into()])
        .with_reg_max(4)
        .with_iou_head(true)
        .with_dfl_margin(4);

    for (tag, cls_loss, mal_gamma) in [
        ("vfl", ClsLossKind::Vfl, 0.0f32),
        ("qfl", ClsLossKind::Qfl, 0.0f32),
        ("mal", ClsLossKind::Bce, 1.5f32),
    ] {
        let mut obj_cfg =
            OmniObjectiveConfig { subcell_weight: 0.25, iou_loss_weight: 0.25, ..Default::default() };
        obj_cfg.loss_cfg.reg_max = mcfg.reg_max;
        obj_cfg.loss_cfg.cls_loss = cls_loss;
        obj_cfg.loss_cfg.mal_gamma = mal_gamma;
        obj_cfg.loss_cfg.tal.stal_min_px = 16.0;
        obj_cfg.loss_cfg.tal.min_box_size = 0.0;
        obj_cfg.validate().unwrap();

        let tcfg = OmniTrainConfig {
            mode: OmniTrainMode::VisionOnly,
            epochs: 5,
            batch_size: 4,
            lr0: 3e-3,
            weight_decay: 0.0,
            warmup_epochs: 0.0,
            use_ema: false,
            val_every: 0,
            seed: 401,
            objective: obj_cfg,
            device: Device::Cpu,
            ..OmniTrainConfig::default()
        };
        let mut tr = new_vision_tr(mcfg.clone(), 402, ds.clone(), None, tcfg, None).unwrap();
        let sum = tr.run(None, None).unwrap();
        assert_eq!(sum.epoch_reports.len(), 5, "{tag}: expected 5 epochs");
        assert!(sum.epoch_reports.iter().all(|r| r.train_loss.is_finite()), "{tag}: non-finite epoch loss");
        let first = sum.epoch_reports[0].train_loss.total;
        let last = sum.epoch_reports.last().unwrap().train_loss.total;
        assert!(last < first, "{tag}: expected convergence on sub-stride data ({first} -> {last})");
    }
}
