//! End-to-end deterministic CPU convergence tests:
//! - Joint Vision-World convergence on `arena` 32×32 (`flow`, `det`, `future_det`, `temporal_det`),
//! - Temporal Occlusion Recovery (`forward_vision_with_prior` beats stateless `forward_vision`),
//! - `VisionOnly` convergence on `folo_data::synthetic` shapes,
//! - `WorldSelfSupervised` training on unboxed `.fep` episodes (pseudo-saliency),
//! - `transfer_from_world_or_vision` partial/upgrade loading.

use std::sync::Arc;

use folo_api::OmniTrainMode;
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::synthetic::{SyntheticConfig, write_yolo};
use folo_data::world::{FrameNormalize, SequenceLoader, SequenceLoaderConfig};
use folo_data::{ImageFormat, Split, open};
use folo_nn::Module;
use folo_omni::{
    FoloOmniModel, OmniModelConfig, OmniObjective, OmniObjectiveConfig, OmniScale, OmniTrainConfig,
    OmniTrainer, OmniWeightsMeta, load_omni_weights, save_omni_weights, transfer_from_world_or_vision,
};
use folo_test_support::TestDir;
use folo_vision::boxes::Xyxy;
use folo_vision::loss::{ImageTargets, LossConfig, detection_loss};
use folo_world::{
    FlowWorldModel, OdeSolver, WorldActionConfig, WorldModelConfig, WorldScale, WorldWeightsMeta,
    save_world_weights,
};

use crate::{make_arena_world_ds, tiny_arena_model_cfg};

#[test]
fn joint_convergence_on_arena_32x32_decreases_all_loss_terms() {
    let ds_dir = TestDir::new("omni-joint-conv-ds");
    let run_dir = TestDir::new("omni-joint-conv-run");
    let train_ds = make_arena_world_ds(&ds_dir, 2, 4, true, 77);

    let mcfg = tiny_arena_model_cfg(2, 0);
    let model = FoloOmniModel::new(mcfg, &mut Rng::seed(1)).unwrap();

    let cfg = OmniTrainConfig {
        mode: OmniTrainMode::Joint,
        epochs: 24,
        batch_size: 8,
        lr0: 2.5e-3,
        weight_decay: 0.0,
        warmup_epochs: 1.0,
        lr_min_ratio: 0.25,
        grad_clip: 5.0,
        use_ema: true,
        self_forcing_prob: 0.0,
        terminal_oversample: 1,
        val_every: 0,
        seed: 7,
        device: Device::Cpu,
        objective: OmniObjectiveConfig {
            t_zero_prob: 0.20,
            logit_mean: -0.55,
            logit_std: 0.7,
            context_noise_prob: 0.0,
            cfg_drop_prob: 0.0,
            det_loss_weight: 0.15,
            iou_loss_weight: 0.25,
            obj_flow_weight: 3.0,
            future_feat_weight: 0.15,
            future_det_weight: 0.15,
            temporal_corrupt_prob: 0.30,
            temporal_det_weight: 0.15,
            // 32x32 24-step smoke test uses legacy CIoU/non-eps_free LossConfig so `tss_raw` does not
            // undergo the initial `< 1.0 -> >= 1.0` box-shrinkage hump inside 24 optimizer steps.
            loss_cfg: LossConfig::default(),
            ..OmniObjectiveConfig::default()
        },
        ..OmniTrainConfig::default()
    };

    let mut trainer = OmniTrainer::new_world(model, train_ds, None, cfg, Some(run_dir.path().to_path_buf()))
        .expect("build joint OmniTrainer");
    let summary = trainer.run(None, None).expect("run joint training");

    assert!(!summary.stopped);
    assert_eq!(summary.epochs_completed, 24);
    assert_eq!(summary.epoch_reports.len(), 24);
    assert!(summary.steps_completed > 0);

    let first = summary.epoch_reports.first().unwrap().train_loss;
    let last = summary.epoch_reports.last().unwrap().train_loss;
    assert!(first.is_finite() && last.is_finite(), "first={first:?}, last={last:?}");

    assert!(
        last.flow < first.flow * 0.80,
        "flow loss should decrease significantly: first={} -> last={}",
        first.flow,
        last.flow
    );
    assert!(
        last.det < first.det * 0.80,
        "det loss should decrease significantly: first={} -> last={}",
        first.det,
        last.det
    );
    assert!(
        last.future_det < first.future_det * 0.80,
        "future_det loss should decrease significantly: first={} -> last={}",
        first.future_det,
        last.future_det
    );
    assert!(
        last.temporal_det < first.temporal_det * 0.80,
        "temporal_det loss should decrease significantly: first={} -> last={}",
        first.temporal_det,
        last.temporal_det
    );

    // Checkpoints written & inference weights loadable via load_omni_weights.
    let last_ckpt = run_dir.path().join("weights").join("last.folo");
    let best_weights = run_dir.path().join("weights").join("best.folo");
    assert!(last_ckpt.is_file(), "weights/last.folo missing");
    assert!(best_weights.is_file(), "weights/best.folo missing");
    let (loaded, meta) = load_omni_weights(&best_weights).unwrap();
    assert_eq!(meta.model.num_classes, 4);
    assert!(!loaded.is_training());
}

#[test]
fn temporal_occlusion_recovery_improves_occluded_detection() {
    let ds_dir = TestDir::new("omni-occ-rec-ds");
    let train_ds = make_arena_world_ds(&ds_dir, 2, 5, true, 123);

    let mcfg = tiny_arena_model_cfg(2, 0).with_reward_done(false);
    let model = FoloOmniModel::new(mcfg, &mut Rng::seed(5)).unwrap();

    let cfg = OmniTrainConfig {
        mode: OmniTrainMode::Joint,
        epochs: 18,
        batch_size: 4,
        lr0: 4e-3,
        weight_decay: 0.0,
        warmup_epochs: 1.0,
        lr_min_ratio: 0.3,
        grad_clip: 5.0,
        use_ema: false,
        self_forcing_prob: 0.0,
        terminal_oversample: 1,
        val_every: 0,
        seed: 19,
        device: Device::Cpu,
        objective: OmniObjectiveConfig {
            t_zero_prob: 1.0,
            context_noise_prob: 0.0,
            cfg_drop_prob: 0.0,
            det_loss_weight: 0.5,
            iou_loss_weight: 0.0,
            obj_flow_weight: 2.0,
            future_feat_weight: 0.5,
            future_det_weight: 0.8,
            temporal_corrupt_prob: 0.9,
            temporal_det_weight: 1.5,
            ..OmniObjectiveConfig::default()
        },
        ..OmniTrainConfig::default()
    };

    let mut trainer = OmniTrainer::new_world(model, train_ds.clone(), None, cfg, None).unwrap();
    trainer.run(None, None).unwrap();
    let trained = trainer.into_model();
    trained.eval();

    // Verify PredictiveFusionGate learned non-zero gamma.
    let gate = trained.predictive_gate.as_ref().expect("predictive_gate enabled");
    let gamma_max = gate
        .p3
        .gamma
        .to_vec::<f32>()
        .unwrap()
        .into_iter()
        .chain(gate.p4.gamma.to_vec::<f32>().unwrap())
        .chain(gate.p5.gamma.to_vec::<f32>().unwrap())
        .map(f32::abs)
        .fold(0.0f32, f32::max);
    assert!(gamma_max > 1e-4, "PredictiveFusionGate gamma should learn non-zero weights, got {gamma_max}");

    // Load a batch with GT boxes and evaluate on a COMPLETELY occluded (all-zero) target frame!
    let loader = SequenceLoader::new(
        train_ds,
        SequenceLoaderConfig {
            batch_size: 8,
            context_len: 2,
            rollout_len: 1,
            size: [32, 32],
            normalize: FrameNormalize::NegOneToOne,
            workers: 0,
            shuffle: false,
            load_boxes: true,
            ..SequenceLoaderConfig::default()
        },
    )
    .unwrap();
    let batch = loader.epoch(0).next().unwrap().unwrap();
    let [b, t, c, h, w] = batch.shape;
    let plane = c * h * w;
    let mut ctx_buf = Vec::with_capacity(b * 2 * plane);
    for bi in 0..b {
        let base = bi * t * plane;
        ctx_buf.extend_from_slice(&batch.frames[base..base + 2 * plane]);
    }
    let ctx = Tensor::from_vec(ctx_buf, [b, 2 * c, h, w]).unwrap();
    let mut act_buf = Vec::with_capacity(b * 2);
    for bi in 0..b {
        let base = bi * (t - 1);
        act_buf.push(batch.actions_discrete[base]);
        act_buf.push(batch.actions_discrete[base + 1]);
    }
    let act = Tensor::from_vec(act_buf, [b, 2]).unwrap();
    let next_boxes = batch.frame_boxes.as_ref().unwrap();
    let targets: Vec<ImageTargets> = (0..b)
        .map(|bi| {
            let mut it = ImageTargets::default();
            for fb in &next_boxes[bi][2] {
                let x1 = ((fb.cx - fb.w * 0.5) * 32.0).clamp(0.0, 32.0);
                let y1 = ((fb.cy - fb.h * 0.5) * 32.0).clamp(0.0, 32.0);
                let x2 = ((fb.cx + fb.w * 0.5) * 32.0).clamp(0.0, 32.0);
                let y2 = ((fb.cy + fb.h * 0.5) * 32.0).clamp(0.0, 32.0);
                if x2 > x1 && y2 > y1 {
                    it.boxes.push(Xyxy::new(x1, y1, x2, y2));
                    it.labels.push(fb.class_id);
                }
            }
            it
        })
        .collect();

    let _ng = no_grad();
    let z0 = Tensor::zeros([b, c, h, w]);
    let t_zero = Tensor::zeros([b]);
    let tau_zero = Tensor::zeros([b]);
    let dyn_out =
        trained.predict_velocity_omni(&z0, &ctx, &t_zero, &tau_zero, &act, None, None, true).unwrap();
    let prior = dyn_out.future_pyramid.expect("future_pyramid emitted");

    // Heavily occluded target frame: full blackout (0.0 in [-1, 1] space).
    let x1_occluded = Tensor::zeros_with([b, c, h, w], DType::F32, Device::Cpu).unwrap();
    let (head_stateless, _, _) = trained.forward_vision(&x1_occluded).unwrap();
    let (head_temporal, _, _) = trained.forward_vision_with_prior(&x1_occluded, &prior).unwrap();

    let lcfg = LossConfig::default();
    let loss_stateless = detection_loss(
        &head_stateless.box_raw,
        &head_stateless.cls_raw,
        &head_stateless.anchors,
        &targets,
        &lcfg,
    )
    .unwrap()
    .total_value;
    let loss_temporal = detection_loss(
        &head_temporal.box_raw,
        &head_temporal.cls_raw,
        &head_temporal.anchors,
        &targets,
        &lcfg,
    )
    .unwrap()
    .total_value;

    assert!(
        loss_temporal < loss_stateless,
        "temporal prior fusion must achieve lower detection loss under full blackout: temporal={loss_temporal} vs stateless={loss_stateless}"
    );
}

#[test]
fn vision_only_convergence_on_synthetic_shapes() {
    let ds_dir = TestDir::new("omni-visonly-ds");
    let run_dir = TestDir::new("omni-visonly-run");
    let synth_cfg = SyntheticConfig { images: 10, imgsz: 32, seed: 31, ..Default::default() };
    write_yolo(&synth_cfg, ds_dir.path(), ImageFormat::Png).unwrap();
    let loaded = open(ds_dir.path()).unwrap();
    let num_classes = loaded.classes.len();
    let train_ds: Arc<dyn folo_data::Dataset> = Arc::new(loaded.split(Split::Train).clone());
    let val_ds: Arc<dyn folo_data::Dataset> = Arc::new(loaded.split(Split::Val).clone());

    let mcfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        num_classes,
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_class_names(loaded.classes.clone());
    let model = FoloOmniModel::new(mcfg, &mut Rng::seed(2)).unwrap();

    let cfg = OmniTrainConfig {
        mode: OmniTrainMode::VisionOnly,
        epochs: 10,
        batch_size: 4,
        lr0: 4e-3,
        weight_decay: 0.0,
        warmup_epochs: 1.0,
        lr_min_ratio: 0.2,
        grad_clip: 5.0,
        use_ema: true,
        val_every: 5,
        seed: 21,
        device: Device::Cpu,
        objective: OmniObjectiveConfig { loss_cfg: LossConfig::default(), ..OmniObjectiveConfig::default() },
        ..OmniTrainConfig::default()
    };

    let mut trainer =
        OmniTrainer::new_vision(model, train_ds, Some(val_ds), cfg, Some(run_dir.path().to_path_buf()))
            .unwrap();
    let summary = trainer.run(None, None).unwrap();
    assert_eq!(summary.epochs_completed, 10);
    assert!(summary.best_val_det_loss.is_some_and(|v| v.is_finite() && v > 0.0));

    let first_det = summary.epoch_reports.first().unwrap().train_loss.det;
    let last_det = summary.epoch_reports.last().unwrap().train_loss.det;
    assert!(
        last_det < first_det * 0.85,
        "VisionOnly det loss should decrease: first={first_det} -> last={last_det}"
    );
    assert_eq!(summary.final_train_loss.flow, 0.0);
    assert!(run_dir.path().join("weights").join("best.folo").is_file());
}

#[test]
fn world_self_supervised_on_unboxed_dataset() {
    let ds_dir = TestDir::new("omni-selfsup-ds");
    // Explicitly generate dataset WITHOUT boxes (`include_boxes = false`).
    let train_ds = make_arena_world_ds(&ds_dir, 2, 6, false, 88);

    let mcfg = tiny_arena_model_cfg(2, 0);
    let model = FoloOmniModel::new(mcfg, &mut Rng::seed(3)).unwrap();

    let cfg = OmniTrainConfig {
        mode: OmniTrainMode::WorldSelfSupervised,
        epochs: 12,
        batch_size: 4,
        lr0: 3e-3,
        weight_decay: 0.0,
        warmup_epochs: 1.0,
        self_forcing_prob: 0.0,
        terminal_oversample: 1,
        val_every: 0,
        seed: 9,
        device: Device::Cpu,
        objective: OmniObjectiveConfig {
            t_zero_prob: 1.0,
            context_noise_prob: 0.0,
            cfg_drop_prob: 0.0,
            obj_flow_weight: 3.0,
            future_feat_weight: 0.15,
            ..OmniObjectiveConfig::default()
        },
        ..OmniTrainConfig::default()
    };

    let mut trainer = OmniTrainer::new_world(model, train_ds, None, cfg, None).unwrap();
    let summary = trainer.run(None, None).unwrap();
    assert_eq!(summary.epochs_completed, 12);

    let first = summary.epoch_reports.first().unwrap().train_loss;
    let last = summary.epoch_reports.last().unwrap().train_loss;
    assert!(first.is_finite() && last.is_finite());
    assert_eq!(last.det, 0.0);
    assert_eq!(last.future_det, 0.0);
    assert_eq!(last.temporal_det, 0.0);
    assert!(last.future_feat > 0.0);
    assert!(
        last.flow < first.flow,
        "WorldSelfSupervised flow loss should decrease: first={} -> last={}",
        first.flow,
        last.flow
    );

    // Direct OmniObjective::compute_world_self_supervised_step smoke check.
    let trained = trainer.into_model();
    let obj = OmniObjective::new(OmniObjectiveConfig { t_zero_prob: 1.0, ..OmniObjectiveConfig::default() })
        .unwrap();
    let mut rng = Rng::seed(4);
    let x1 = Tensor::randn([2, 3, 32, 32], 0.0, 0.3, &mut rng);
    let ctx = Tensor::randn([2, 6, 32, 32], 0.0, 0.3, &mut rng);
    let act = Tensor::from_vec(vec![0u32, 1, 2, 3], [2, 2]).unwrap();
    let (ol, _) = obj
        .compute_world_self_supervised_step(&trained, None, &x1, &ctx, &act, None, None, None, &mut rng)
        .unwrap();
    assert!(ol.is_finite() && ol.det == 0.0 && ol.flow > 0.0);
}

#[test]
fn transfer_from_world_or_vision_loads_compatible_weights_and_skips_mismatched() {
    let dir = TestDir::new("omni-transfer");
    let src_cfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        4,
        2,
        WorldActionConfig::Discrete { num_actions: 9 },
    );
    let src_model = FoloOmniModel::new(src_cfg.clone(), &mut Rng::seed(40)).unwrap();
    let src_meta = OmniWeightsMeta::new(src_cfg, OdeSolver::Euler, 4, None).unwrap();
    let src_path = dir.path().join("src_omni.folo");
    save_omni_weights(&src_path, &src_model, &src_meta, None).unwrap();

    // Target model has different num_classes (6 vs 4) and memory_channels (8 vs 0):
    // encoder, neck, box branches, dynamics down/up/out must transfer while cls_out/memory skip cleanly!
    let dst_cfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        6,
        2,
        WorldActionConfig::Discrete { num_actions: 9 },
    )
    .with_memory_channels(8);
    let dst_model = FoloOmniModel::new(dst_cfg, &mut Rng::seed(41)).unwrap();

    let report = transfer_from_world_or_vision(&dst_model, &src_path).unwrap();
    assert_eq!(report.source_task, "omni");
    assert!(report.loaded > 20, "expected many compatible tensors loaded, got {}", report.loaded);
    assert!(!report.skipped_names.is_empty(), "expected mismatched class/memory tensors skipped");
    assert!(report.loaded_names.iter().any(|n| n == "encoder.stem_conv.conv.weight"));
    assert!(report.loaded_names.iter().any(|n| n == "dynamics.in_conv.weight"));
    assert!(report.skipped_names.iter().any(|n| n.contains("detect_head.cls.p3.out")));
    assert!(report.skipped_names.iter().any(|n| n.contains("dynamics.mid.memory")));

    // Verify copied tensor bits match source identically.
    let src_stem = src_model
        .named_tensors()
        .into_iter()
        .find(|nt| nt.name == "encoder.stem_conv.conv.weight")
        .unwrap()
        .tensor
        .to_vec::<f32>()
        .unwrap();
    let dst_stem = dst_model
        .named_tensors()
        .into_iter()
        .find(|nt| nt.name == "encoder.stem_conv.conv.weight")
        .unwrap()
        .tensor
        .to_vec::<f32>()
        .unwrap();
    assert_eq!(src_stem, dst_stem);
}

#[test]
fn joint_requires_box_sidecar_and_validates_ordered_class_names() {
    // 1. Joint mode must reject a world dataset that has no box sidecar.
    let unboxed_dir = TestDir::new("omni-joint-unboxed");
    let unboxed_ds = make_arena_world_ds(&unboxed_dir, 2, 4, false, 61);
    let mcfg = tiny_arena_model_cfg(2, 0);
    let model = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(1)).unwrap();
    let cfg = OmniTrainConfig { mode: OmniTrainMode::Joint, epochs: 1, ..OmniTrainConfig::default() };
    let err = OmniTrainer::new_world(model, unboxed_ds, None, cfg.clone(), None).err();
    assert!(err.is_some(), "Joint mode must reject world datasets without box sidecars");

    // 2. Joint mode must reject swapped class_names order.
    let boxed_dir = TestDir::new("omni-joint-swapped");
    let boxed_ds = make_arena_world_ds(&boxed_dir, 2, 4, true, 62);
    let mut swapped_classes = mcfg.class_names.clone();
    swapped_classes.swap(0, 1);
    let bad_joint_cfg = mcfg.with_class_names(swapped_classes);
    let bad_joint_model = FoloOmniModel::new(bad_joint_cfg, &mut Rng::seed(2)).unwrap();
    let err_swap = OmniTrainer::new_world(bad_joint_model, boxed_ds, None, cfg, None).err();
    assert!(err_swap.is_some(), "Joint mode must reject swapped class_names order");

    // 3. VisionOnly mode must reject swapped class_names order.
    let vis_dir = TestDir::new("omni-vis-swapped");
    let synth_cfg = SyntheticConfig { images: 4, imgsz: 32, seed: 63, ..Default::default() };
    write_yolo(&synth_cfg, vis_dir.path(), ImageFormat::Png).unwrap();
    let loaded = open(vis_dir.path()).unwrap();
    let train_ds: Arc<dyn folo_data::Dataset> = Arc::new(loaded.split(Split::Train).clone());
    let mut vis_swapped = loaded.classes.clone();
    vis_swapped.swap(0, 1);
    let bad_vis_mcfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        vis_swapped.len(),
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_class_names(vis_swapped);
    let bad_vis_model = FoloOmniModel::new(bad_vis_mcfg, &mut Rng::seed(3)).unwrap();
    let vis_cfg =
        OmniTrainConfig { mode: OmniTrainMode::VisionOnly, epochs: 1, ..OmniTrainConfig::default() };
    let err_vis = OmniTrainer::new_vision(bad_vis_model, train_ds, None, vis_cfg, None).err();
    assert!(err_vis.is_some(), "VisionOnly mode must reject swapped class_names order");
}

#[test]
fn transfer_from_standalone_flow_world_model_and_atomic_zero_match_rejection() {
    let dir = TestDir::new("omni-transfer-world");

    // 1. Standalone FlowWorldModel -> FoloOmniModel::dynamics.*
    let wcfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [32, 32],
        2,
        WorldActionConfig::Discrete { num_actions: 9 },
    );
    let world_model = FlowWorldModel::new(wcfg.clone(), &mut Rng::seed(70)).unwrap();
    let wmeta = WorldWeightsMeta::new(wcfg, OdeSolver::Euler, 4, None).unwrap();
    let world_path = dir.path().join("standalone_world.folo");
    save_world_weights(&world_path, &world_model, &wmeta, None).unwrap();

    let omni_cfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        4,
        2,
        WorldActionConfig::Discrete { num_actions: 9 },
    );
    let omni_model = FoloOmniModel::new(omni_cfg, &mut Rng::seed(71)).unwrap();

    let report = transfer_from_world_or_vision(&omni_model, &world_path).unwrap();
    assert_eq!(report.source_task, "world");
    assert!(report.loaded > 20, "expected FlowWorldModel dynamics tensors loaded, got {}", report.loaded);
    assert!(report.loaded_names.iter().any(|n| n == "dynamics.in_conv.weight"));
    assert!(report.loaded_names.iter().any(|n| n == "dynamics.out_conv.weight"));
    assert!(report.skipped_names.iter().any(|n| n == "encoder.stem_conv.conv.weight"));

    let src_in = world_model
        .named_tensors()
        .into_iter()
        .find(|nt| nt.name == "in_conv.weight")
        .unwrap()
        .tensor
        .to_vec::<f32>()
        .unwrap();
    let dst_in = omni_model
        .named_tensors()
        .into_iter()
        .find(|nt| nt.name == "dynamics.in_conv.weight")
        .unwrap()
        .tensor
        .to_vec::<f32>()
        .unwrap();
    assert_eq!(src_in, dst_in, "transferred FlowWorldModel in_conv.weight must be bit-identical");

    // 2. Incompatible standalone checkpoint (zero shape-compatible tensors) must return Invalid
    //    and leave every destination model tensor completely untouched.
    let bad_wcfg =
        WorldModelConfig::new(WorldScale::Nano, [64, 64], 4, WorldActionConfig::Continuous { dim: 7 })
            .with_latent_channels(4)
            .with_reward_done(false);
    let bad_world = FlowWorldModel::new(bad_wcfg.clone(), &mut Rng::seed(72)).unwrap();
    let bad_wmeta = WorldWeightsMeta::new(bad_wcfg, OdeSolver::Euler, 4, None).unwrap();
    let bad_path = dir.path().join("incompatible_world.folo");
    save_world_weights(&bad_path, &bad_world, &bad_wmeta, None).unwrap();

    let before_bits: Vec<(String, Vec<u32>)> = omni_model
        .named_tensors()
        .into_iter()
        .map(|nt| (nt.name, nt.tensor.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect()))
        .collect();
    let err = transfer_from_world_or_vision(&omni_model, &bad_path);
    assert!(err.is_err(), "zero-match standalone file must return Err(OmniError::Invalid)");
    let after_bits: Vec<(String, Vec<u32>)> = omni_model
        .named_tensors()
        .into_iter()
        .map(|nt| (nt.name, nt.tensor.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect()))
        .collect();
    assert_eq!(before_bits, after_bits, "failed transfer must leave all model tensors untouched");
}
