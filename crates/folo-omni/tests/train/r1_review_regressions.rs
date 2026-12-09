//! Regression tests for PR #1004 Round 1 dual-review findings:
//! - Co-training checkpoint resume state, required reattachment, and uninterrupted vs resumed parity.
//! - Joint pixel auxiliary vision class order check when `model.class_names` is empty.
//! - `JointComposite` end-to-end partial-NaN rejection (healthy PSNR + NaN det head never overwrites `best.folo`).
//! - `VisionOnly` validation immediate non-finite batch abort.
//! - Standalone `step_world_batch` & `step_vision_batch` honoring `freeze_encoder_epochs`.
//! - `combine_object_and_motion_weight_map` zero-dim, F16 `motion_flow_weight == 0.0`, `1e37` overflow-free,
//!   all-zero base, and NaN propagation + `jepa_future_feat_loss` F16/autocast safety.

use std::collections::BTreeMap;
use std::sync::Arc;

use folo_api::OmniTrainMode;
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, autocast, no_grad};
use folo_data::synthetic::{SyntheticConfig, write_yolo};
use folo_data::world::{
    FrameBox, FrameNormalize, SequenceLoader, SequenceLoaderConfig, StartPadding, WindowSampling,
    WorldBoxSidecar, WorldDataset, WorldSynthConfig, open_world, write_world_synth,
};
use folo_data::{AugmentConfig, DataLoader, Dataset, ImageFormat, LoaderConfig, Split, open};
use folo_nn::Module;
use folo_omni::{
    FoloOmniModel, FuturePyramid, OmniBestMetric, OmniModelConfig, OmniNeckFeatures, OmniScale,
    OmniTrainConfig, OmniTrainer, combine_object_and_motion_weight_map, jepa_future_feat_loss,
};
use folo_test_support::TestDir;
use folo_world::{LatentEpisodeCache, WorldActionConfig, WorldVae, WorldVaeConfig};

use crate::{make_arena_world_ds, tiny_arena_model_cfg};

fn snapshot_param_bits(m: &FoloOmniModel) -> Vec<(String, Vec<u32>)> {
    m.named_parameters()
        .into_iter()
        .map(|(n, p)| (n, p.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect()))
        .collect()
}

struct RenamedVisionDs {
    inner: Arc<dyn Dataset>,
    classes: Vec<String>,
}

impl Dataset for RenamedVisionDs {
    fn len(&self) -> usize {
        self.inner.len()
    }
    fn get(&self, index: usize) -> folo_data::Result<folo_data::Sample> {
        self.inner.get(index)
    }
    fn boxes(&self, index: usize) -> &[folo_data::BBox] {
        self.inner.boxes(index)
    }
    fn class_names(&self) -> &[String] {
        &self.classes
    }
    fn split(&self) -> Split {
        self.inner.split()
    }
}

struct SidecarOverrideWorldDs {
    inner: Arc<dyn WorldDataset>,
    sidecar: WorldBoxSidecar,
}

impl WorldDataset for SidecarOverrideWorldDs {
    fn len(&self) -> usize {
        self.inner.len()
    }
    fn split(&self) -> Split {
        self.inner.split()
    }
    fn action_space(&self) -> &folo_data::world::ActionSpace {
        self.inner.action_space()
    }
    fn fps(&self) -> f32 {
        self.inner.fps()
    }
    fn resolution(&self) -> [u32; 2] {
        self.inner.resolution()
    }
    fn has_rewards(&self) -> bool {
        self.inner.has_rewards()
    }
    fn has_dones(&self) -> bool {
        self.inner.has_dones()
    }
    fn episode_len(&self, ep: usize) -> usize {
        self.inner.episode_len(ep)
    }
    fn episode_id(&self, ep: usize) -> &str {
        self.inner.episode_id(ep)
    }
    fn episode_resolution(&self, ep: usize) -> [u32; 2] {
        self.inner.episode_resolution(ep)
    }
    fn get_frame(&self, ep: usize, frame: usize) -> folo_data::Result<folo_data::Image> {
        self.inner.get_frame(ep, frame)
    }
    fn get_raw_rgb24(&self, ep: usize, frame: usize) -> Option<&[u8]> {
        self.inner.get_raw_rgb24(ep, frame)
    }
    fn get_transitions(&self, ep: usize) -> folo_data::Result<folo_data::world::EpisodeTransitions> {
        self.inner.get_transitions(ep)
    }
    fn get_meta_json(&self, ep: usize) -> folo_data::Result<Option<String>> {
        self.inner.get_meta_json(ep)
    }
    fn load_boxes(&self) -> folo_data::Result<Option<WorldBoxSidecar>> {
        Ok(Some(self.sidecar.clone()))
    }
}

#[test]
fn co_training_resume_requires_reattach_and_matches_uninterrupted_bit_exactly() {
    let world_dir = TestDir::new("omni-cotrain-res-world");
    let vis_dir = TestDir::new("omni-cotrain-res-vis");
    let run_dir = TestDir::new("omni-cotrain-res-run");

    // 2 episodes x 4 steps => 8 windows => with batch_size=2, 4 world steps per epoch;
    // use aux_vision_every=3 so epoch 0 ends mid-cadence (`world_steps_since_aux = 1`) AND
    // 6 aux images / batch_size=2 => 3 batches per aux epoch so epoch 0 ends mid-aux-epoch!
    let train_world = make_arena_world_ds(&world_dir, 2, 4, false, 6101);
    let synth_cfg = SyntheticConfig { images: 6, imgsz: 32, seed: 6102, ..Default::default() };
    write_yolo(&synth_cfg, vis_dir.path(), ImageFormat::Png).unwrap();
    let loaded_vis = open(vis_dir.path()).unwrap();
    let vis_ds: Arc<dyn Dataset> = Arc::new(loaded_vis.split(Split::Train).clone());

    let mcfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        loaded_vis.classes.len(),
        2,
        WorldActionConfig::Discrete { num_actions: 9 },
    )
    .with_class_names(loaded_vis.classes.clone())
    .with_reward_done(false);
    let init_model = FoloOmniModel::new(mcfg, &mut Rng::seed(6103)).unwrap();

    let tcfg = OmniTrainConfig {
        mode: OmniTrainMode::WorldSelfSupervised,
        epochs: 3,
        batch_size: 2,
        lr0: 1e-3,
        weight_decay: 0.0,
        warmup_epochs: 0.0,
        use_ema: false,
        self_forcing_prob: 0.0,
        aux_vision_every: 3,
        aux_vision_weight: 0.5,
        val_every: 0,
        seed: 6104,
        device: Device::Cpu,
        ..OmniTrainConfig::default()
    };
    let aug = Some(AugmentConfig {
        mosaic: 0.0,
        mixup: 0.0,
        copy_paste: 0.0,
        fliplr: 0.5,
        ..AugmentConfig::default()
    });

    // 1. Uninterrupted 3-epoch co-training baseline.
    let mut full = OmniTrainer::new_world(
        init_model.clone_weights().unwrap(),
        train_world.clone(),
        None,
        tcfg.clone(),
        None,
    )
    .unwrap()
    .with_aux_vision_dataset(vis_ds.clone(), aug)
    .unwrap();
    let full_sum = full.run(None, None).unwrap();
    let full_bits = snapshot_param_bits(full.model());

    // 2. Run epoch 0, save checkpoint, then resume for epochs 1..3.
    let mut split = OmniTrainer::new_world(
        init_model,
        train_world.clone(),
        None,
        tcfg,
        Some(run_dir.path().to_path_buf()),
    )
    .unwrap()
    .with_aux_vision_dataset(vis_ds.clone(), aug)
    .unwrap();
    let _ep0 = split.train_epoch(0, None).unwrap().expect("epoch 0");
    drop(split);

    let ckpt = run_dir.path().join("weights").join("last.folo");

    // 2a. Resuming WITHOUT reattaching aux vision dataset MUST error on train_epoch, run_steps, and run!
    let mut missing_aux =
        OmniTrainer::resume(&ckpt, train_world.clone(), None, Some(run_dir.path().to_path_buf())).unwrap();
    assert!(
        missing_aux.train_epoch(1, None).is_err(),
        "train_epoch must reject resumed co-training checkpoint without with_aux_vision_dataset"
    );
    assert!(
        missing_aux.run_steps(1, None, None).is_err(),
        "run_steps must reject resumed co-training checkpoint without with_aux_vision_dataset"
    );
    assert!(
        missing_aux.run(None, None).is_err(),
        "run must reject resumed co-training checkpoint without with_aux_vision_dataset"
    );

    // 2b. Reattaching the auxiliary dataset restores exact cursor + cadence and matches bit-for-bit!
    let mut resumed = missing_aux.with_aux_vision_dataset(vis_ds, aug).unwrap();
    let res_sum = resumed.run(None, None).unwrap();
    assert_eq!(res_sum.epoch_reports.len(), 2);
    assert_eq!(
        res_sum.epoch_reports[0].train_loss.total.to_bits(),
        full_sum.epoch_reports[1].train_loss.total.to_bits(),
        "epoch 2 loss must be bit-identical after co-training resume"
    );
    assert_eq!(
        res_sum.epoch_reports[1].train_loss.total.to_bits(),
        full_sum.epoch_reports[2].train_loss.total.to_bits(),
        "epoch 3 loss must be bit-identical after co-training resume"
    );
    let res_bits = snapshot_param_bits(resumed.model());
    assert_eq!(
        res_bits, full_bits,
        "resumed co-training model weights must be bit-identical to uninterrupted run"
    );
}

#[test]
fn pixel_joint_rejects_swapped_aux_vision_classes_when_model_class_names_empty() {
    let world_dir = TestDir::new("omni-pix-aux-cls-world");
    let vis_dir = TestDir::new("omni-pix-aux-cls-vis");
    let base_world = make_arena_world_ds(&world_dir, 1, 4, false, 6201);
    let ep_id = base_world.episode_id(0).to_string();
    let n = base_world.episode_len(0);
    let sidecar = WorldBoxSidecar {
        classes: vec!["a".into(), "b".into()],
        episodes: BTreeMap::from([(
            ep_id,
            vec![vec![FrameBox { class_id: 0, cx: 0.5, cy: 0.5, w: 0.2, h: 0.2 }]; n],
        )]),
    };
    let boxed_world: Arc<dyn WorldDataset> = Arc::new(SidecarOverrideWorldDs { inner: base_world, sidecar });

    let synth = SyntheticConfig { images: 2, imgsz: 32, seed: 6202, ..Default::default() };
    write_yolo(&synth, vis_dir.path(), ImageFormat::Png).unwrap();
    let loaded = open(vis_dir.path()).unwrap();
    let base_vis: Arc<dyn Dataset> = Arc::new(loaded.split(Split::Train).clone());
    let swapped_vis: Arc<dyn Dataset> =
        Arc::new(RenamedVisionDs { inner: base_vis.clone(), classes: vec!["b".into(), "a".into()] });
    let matching_vis: Arc<dyn Dataset> =
        Arc::new(RenamedVisionDs { inner: base_vis, classes: vec!["a".into(), "b".into()] });

    // Empty `model.class_names` with `num_classes = 2`.
    let mcfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        2,
        2,
        WorldActionConfig::Discrete { num_actions: 9 },
    )
    .with_reward_done(false);
    assert!(mcfg.class_names.is_empty());
    let model = FoloOmniModel::new(mcfg, &mut Rng::seed(6203)).unwrap();
    let tcfg = OmniTrainConfig {
        mode: OmniTrainMode::Joint,
        epochs: 1,
        batch_size: 2,
        use_ema: false,
        aux_vision_every: 1,
        val_every: 0,
        seed: 6204,
        device: Device::Cpu,
        ..OmniTrainConfig::default()
    };

    let t_bad =
        OmniTrainer::new_world(model.clone_weights().unwrap(), boxed_world.clone(), None, tcfg.clone(), None)
            .unwrap();
    assert!(
        t_bad.with_aux_vision_dataset(swapped_vis, None).is_err(),
        "pixel Joint must reject swapped aux classes [b, a] vs world [a, b] even when model.class_names is empty"
    );

    let t_ok = OmniTrainer::new_world(model, boxed_world, None, tcfg, None).unwrap();
    assert!(t_ok.with_aux_vision_dataset(matching_vis, None).is_ok());
}

#[test]
fn joint_composite_and_vision_only_reject_partial_or_batch_nan_validation() {
    // 1. JointComposite: healthy epoch 1 writes best.folo; epoch 2 corrupts detect_head on EMA to NaN
    //    while dynamics stays finite => val_psnr_1step is finite, val_map50 is None => rep2.is_best MUST be false!
    let train_dir = TestDir::new("omni-pnan-train");
    let val_dir = TestDir::new("omni-pnan-val");
    let run_dir = TestDir::new("omni-pnan-run");
    let train_ds = make_arena_world_ds(&train_dir, 2, 4, true, 6301);
    let val_ds = make_arena_world_ds(&val_dir, 1, 4, true, 6302);

    let mcfg = tiny_arena_model_cfg(2, 0).with_reward_done(false);
    let model = FoloOmniModel::new(mcfg, &mut Rng::seed(6303)).unwrap();
    let tcfg = OmniTrainConfig {
        mode: OmniTrainMode::Joint,
        epochs: 2,
        batch_size: 2,
        lr0: 1e-3,
        weight_decay: 0.0,
        warmup_epochs: 0.0,
        use_ema: true,
        self_forcing_prob: 0.0,
        best_metric: OmniBestMetric::joint_balanced(),
        val_every: 1,
        val_episodes: 1,
        val_horizon: 2,
        seed: 6304,
        device: Device::Cpu,
        ..OmniTrainConfig::default()
    };
    let mut trainer =
        OmniTrainer::new_world(model, train_ds, Some(val_ds), tcfg, Some(run_dir.path().to_path_buf()))
            .unwrap();
    let rep1 = trainer.train_epoch(0, None).unwrap().expect("epoch 1");
    assert!(rep1.is_best);
    assert!(rep1.val_psnr_1step.is_some_and(f32::is_finite));
    assert!(rep1.val_map50.is_some_and(f32::is_finite));
    let best_path = run_dir.path().join("weights").join("best.folo");
    let ep1_best_bytes = std::fs::read(&best_path).unwrap();

    // Corrupt detect_head on EMA to NaN while keeping dynamics finite.
    {
        let _ng = no_grad();
        let det_w = trainer
            .ema_model()
            .unwrap()
            .named_tensors()
            .into_iter()
            .find(|nt| nt.name.starts_with("detect_head."))
            .expect("detect_head tensor")
            .tensor;
        let nan_t = Tensor::full_with(det_w.dims(), f64::NAN, det_w.dtype(), det_w.device()).unwrap();
        det_w.copy_from(&nan_t).unwrap();
    }
    let rep2 = trainer.train_epoch(1, None).unwrap().expect("epoch 2");
    assert!(rep2.val_psnr_1step.is_some_and(f32::is_finite), "dynamics rollout remained finite");
    assert_eq!(rep2.val_det_loss, None);
    assert_eq!(rep2.val_map50, None);
    assert!(!rep2.is_best, "partial-NaN detection validation must NEVER become is_best under JointComposite");
    assert_eq!(
        std::fs::read(&best_path).unwrap(),
        ep1_best_bytes,
        "best.folo must not be overwritten by partially-diverged checkpoint"
    );

    // 2. VisionOnly validation immediately aborts on non-finite batch with val_det_loss=None, val_map50=None!
    let vis_dir = TestDir::new("omni-vnan-vis");
    let vis_run = TestDir::new("omni-vnan-run");
    let synth = SyntheticConfig { images: 4, imgsz: 32, seed: 6305, ..Default::default() };
    write_yolo(&synth, vis_dir.path(), ImageFormat::Png).unwrap();
    let loaded = open(vis_dir.path()).unwrap();
    let vis_ds: Arc<dyn Dataset> = Arc::new(loaded.split(Split::Train).clone());
    let vis_mcfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        loaded.classes.len(),
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_class_names(loaded.classes.clone());
    let vis_model = FoloOmniModel::new(vis_mcfg, &mut Rng::seed(6306)).unwrap();
    let vis_tcfg = OmniTrainConfig {
        mode: OmniTrainMode::VisionOnly,
        epochs: 2,
        batch_size: 2,
        lr0: 1e-3,
        weight_decay: 0.0,
        warmup_epochs: 0.0,
        use_ema: true,
        best_metric: OmniBestMetric::joint_balanced(),
        val_every: 1,
        seed: 6307,
        device: Device::Cpu,
        ..OmniTrainConfig::default()
    };
    let mut vis_trainer = OmniTrainer::new_vision(
        vis_model,
        vis_ds.clone(),
        Some(vis_ds),
        vis_tcfg,
        Some(vis_run.path().to_path_buf()),
    )
    .unwrap();
    let vrep1 = vis_trainer.train_epoch(0, None).unwrap().expect("vis ep 1");
    assert!(vrep1.is_best && vrep1.val_det_loss.is_some_and(f32::is_finite));
    {
        let _ng = no_grad();
        let det_w = vis_trainer
            .ema_model()
            .unwrap()
            .named_tensors()
            .into_iter()
            .find(|nt| nt.name.starts_with("detect_head."))
            .expect("detect_head tensor")
            .tensor;
        let nan_t = Tensor::full_with(det_w.dims(), f64::NAN, det_w.dtype(), det_w.device()).unwrap();
        det_w.copy_from(&nan_t).unwrap();
    }
    let vrep2 = vis_trainer.train_epoch(1, None).unwrap().expect("vis ep 2");
    assert_eq!(vrep2.val_det_loss, None, "VisionOnly must abort immediately on non-finite val batch");
    assert_eq!(vrep2.val_map50, None);
    assert!(!vrep2.is_best);
}

#[test]
fn standalone_step_world_and_vision_batch_honor_freeze_encoder_epochs() {
    // 1. Standalone `step_world_batch` with `freeze_encoder_epochs = 1` keeps encoder & neck bitwise frozen.
    let world_dir = TestDir::new("omni-step-freeze-world");
    let train_ds = make_arena_world_ds(&world_dir, 2, 4, true, 6401);
    let mcfg = tiny_arena_model_cfg(2, 0).with_reward_done(false);
    let model = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(6402)).unwrap();
    let init_world_bits = snapshot_param_bits(&model);

    let tcfg = OmniTrainConfig {
        mode: OmniTrainMode::Joint,
        epochs: 2,
        batch_size: 2,
        lr0: 1e-3,
        freeze_encoder_epochs: 1,
        weight_decay: 1e-2,
        warmup_epochs: 0.0,
        use_ema: false,
        self_forcing_prob: 0.0,
        val_every: 0,
        seed: 6403,
        device: Device::Cpu,
        ..OmniTrainConfig::default()
    };
    let mut w_trainer = OmniTrainer::new_world(model, train_ds.clone(), None, tcfg, None).unwrap();
    let seq_loader = SequenceLoader::new(
        train_ds,
        SequenceLoaderConfig {
            batch_size: 2,
            context_len: 2,
            rollout_len: 1,
            size: [32, 32],
            start_padding: StartPadding::RepeatFirst,
            sampling: WindowSampling::AllWindows,
            normalize: FrameNormalize::NegOneToOne,
            workers: 0,
            load_boxes: true,
            ..SequenceLoaderConfig::default()
        },
    )
    .unwrap();
    let w_batch = seq_loader.epoch(0).next().unwrap().unwrap();
    let wl = w_trainer.step_world_batch(&w_batch).unwrap();
    assert!(wl.is_finite());

    let after_world_bits = snapshot_param_bits(w_trainer.model());
    let mut w_enc = 0usize;
    let mut w_other = 0usize;
    for ((n, b0), (_, b1)) in init_world_bits.iter().zip(after_world_bits.iter()) {
        if n.starts_with("encoder.") || n.starts_with("neck.") {
            assert_eq!(b0, b1, "step_world_batch must keep `{n}` bitwise frozen during epoch 0");
            w_enc += 1;
        } else if b0 != b1 {
            w_other += 1;
        }
    }
    assert!(w_enc > 10 && w_other > 5);

    // 2. Standalone `step_vision_batch` with `freeze_encoder_epochs = 1` keeps encoder & neck bitwise frozen.
    let vis_dir = TestDir::new("omni-step-freeze-vis");
    let synth = SyntheticConfig { images: 4, imgsz: 32, seed: 6404, ..Default::default() };
    write_yolo(&synth, vis_dir.path(), ImageFormat::Png).unwrap();
    let loaded = open(vis_dir.path()).unwrap();
    let vis_ds: Arc<dyn Dataset> = Arc::new(loaded.split(Split::Train).clone());
    let vis_mcfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        loaded.classes.len(),
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_class_names(loaded.classes.clone());
    let vis_model = FoloOmniModel::new(vis_mcfg, &mut Rng::seed(6405)).unwrap();
    let init_vis_bits = snapshot_param_bits(&vis_model);

    let vis_tcfg = OmniTrainConfig {
        mode: OmniTrainMode::VisionOnly,
        epochs: 2,
        batch_size: 2,
        lr0: 1e-3,
        freeze_encoder_epochs: 1,
        weight_decay: 1e-2,
        warmup_epochs: 0.0,
        use_ema: false,
        val_every: 0,
        seed: 6406,
        device: Device::Cpu,
        ..OmniTrainConfig::default()
    };
    let mut v_trainer = OmniTrainer::new_vision(vis_model, vis_ds.clone(), None, vis_tcfg, None).unwrap();
    let v_loader = DataLoader::new(
        vis_ds,
        LoaderConfig { batch_size: 2, imgsz: 32, workers: 0, augment: None, ..LoaderConfig::default() },
    )
    .unwrap();
    let v_batch = v_loader.epoch(0).next().unwrap().unwrap();
    let vl = v_trainer.step_vision_batch(&v_batch).unwrap();
    assert!(vl.is_finite());

    let after_vis_bits = snapshot_param_bits(v_trainer.model());
    let mut v_enc = 0usize;
    let mut v_head = 0usize;
    for ((n, b0), (_, b1)) in init_vis_bits.iter().zip(after_vis_bits.iter()) {
        if n.starts_with("encoder.") || n.starts_with("neck.") {
            assert_eq!(b0, b1, "step_vision_batch must keep `{n}` bitwise frozen during epoch 0");
            v_enc += 1;
        } else if n.starts_with("detect_head.") && b0 != b1 {
            v_head += 1;
        }
    }
    assert!(v_enc > 10 && v_head > 2);
}

#[test]
fn combine_weight_map_and_jepa_loss_edge_cases_overflow_and_f16_safety() {
    // 1. Zero dimension must be rejected cleanly.
    let z_base = Tensor::zeros([0, 1, 4, 4]);
    let z_sal = Tensor::zeros([0, 1, 4, 4]);
    assert!(combine_object_and_motion_weight_map(&z_base, &z_sal, 1.0).is_err());

    // 2. `motion_flow_weight == 0.0` with F16 `base_weight_map` returns detached F32 consistently.
    let base_f16 = Tensor::ones([1, 1, 4, 4]).to_dtype(DType::F16).unwrap().requires_grad_();
    let sal_f32 = Tensor::zeros([1, 1, 4, 4]);
    let out_zero_w = combine_object_and_motion_weight_map(&base_f16, &sal_f32, 0.0).unwrap();
    assert_eq!(out_zero_w.dtype(), DType::F32);
    assert!(!out_zero_w.requires_grad());

    // 3. Huge `motion_flow_weight = 1e37` never overflows F32 and maintains exact mean == 1.0.
    let base_ones = Tensor::ones([1, 1, 4, 4]);
    let mut sal_vec = vec![0.0f32; 16];
    sal_vec[5] = 1.0;
    let sal_spike = Tensor::from_vec(sal_vec, [1, 1, 4, 4]).unwrap();
    let out_huge = combine_object_and_motion_weight_map(&base_ones, &sal_spike, 1e37).unwrap();
    let hv = out_huge.to_vec::<f32>().unwrap();
    assert!(hv.iter().all(|v| v.is_finite()), "motion_flow_weight=1e37 must not overflow F32: {hv:?}");
    let mean_h: f64 = hv.iter().map(|&v| v as f64).sum::<f64>() / hv.len() as f64;
    assert!((mean_h - 1.0).abs() < 1e-5, "huge motion_flow_weight mean must be 1.0, got {mean_h}");
    assert!((hv[5] - 16.0).abs() < 1e-4, "single moving pixel should carry ~16x weight");

    // 4. All-zero base + all-zero motion_sal cleanly yields uniform 1.0.
    let zeros = Tensor::zeros([1, 1, 4, 4]);
    let out_all_zero = combine_object_and_motion_weight_map(&zeros, &zeros, 2.0).unwrap();
    let zv = out_all_zero.to_vec::<f32>().unwrap();
    assert!(zv.iter().all(|&v| (v - 1.0).abs() < 1e-6), "all-zero map must yield uniform 1.0: {zv:?}");

    // 5. Non-finite NaN input propagates non-finite (never silently clamped to uniform 1.0).
    let nan_base = Tensor::full([1, 1, 4, 4], f32::NAN);
    let out_nan = combine_object_and_motion_weight_map(&nan_base, &zeros, 2.0).unwrap();
    assert!(out_nan.to_vec::<f32>().unwrap().iter().any(|v| v.is_nan()));

    // 6. `jepa_future_feat_loss` handles F16 `weight_4d` & F16 features under `autocast()` cleanly.
    let mut rng = Rng::seed(6501);
    let f3 = Tensor::randn([2, 6, 4, 4], 0.0, 0.5, &mut rng).detach().requires_grad_();
    let f4 = Tensor::randn([2, 8, 2, 2], 0.0, 0.5, &mut rng).detach().requires_grad_();
    let f5 = Tensor::randn([2, 8, 1, 1], 0.0, 0.5, &mut rng).detach().requires_grad_();
    let tgt = OmniNeckFeatures {
        n3: Tensor::randn([2, 6, 4, 4], 0.0, 0.5, &mut rng).to_dtype(DType::F16).unwrap(),
        n4: Tensor::randn([2, 8, 2, 2], 0.0, 0.5, &mut rng).to_dtype(DType::F16).unwrap(),
        n5: Tensor::randn([2, 8, 1, 1], 0.0, 0.5, &mut rng).to_dtype(DType::F16).unwrap(),
    };
    let w_f16 = Tensor::from_slice(&[0.5f32, 0.9], [2, 1, 1, 1]).unwrap().to_dtype(DType::F16).unwrap();
    let loss = {
        let _amp = autocast();
        let pred = FuturePyramid {
            f3: f3.to_dtype(DType::F16).unwrap(),
            f4: f4.to_dtype(DType::F16).unwrap(),
            f5: f5.to_dtype(DType::F16).unwrap(),
        };
        jepa_future_feat_loss(&pred, &tgt, &w_f16, 0.5).unwrap()
    };
    assert_eq!(loss.dtype(), DType::F32);
    let lv = loss.item::<f32>().unwrap();
    assert!(lv.is_finite() && lv > 0.0, "expected finite positive F32 JEPA loss, got {lv}");
    let grads = loss.backward().unwrap();
    for leaf in [&f3, &f4, &f5] {
        let g = grads.get(leaf).expect("grad").to_vec::<f32>().unwrap();
        assert!(g.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn f16_latent_cache_rejected_by_new_latent_from_cache() {
    let Ok(ctx) = folo_gpu::GpuContext::shared() else {
        eprintln!("note: skipping F16 latent cache test, no GPU adapter");
        return;
    };
    if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
        eprintln!("note: skipping F16 latent cache test on software adapter");
        return;
    }
    if !ctx.caps().shader_f16 {
        eprintln!("note: skipping F16 latent cache test, adapter lacks SHADER_F16");
        return;
    }
    let Ok(gpu_dev) = folo_gpu::init() else {
        return;
    };

    let dir = TestDir::new("omni-r2-f16-cache");
    let synth_cfg = WorldSynthConfig {
        environment: "arena".into(),
        episodes: 2,
        val_fraction: 0.0,
        resolution: [128, 128],
        max_steps: 5,
        seed: 7101,
        include_boxes: false,
        ..WorldSynthConfig::default()
    };
    write_world_synth(&synth_cfg, dir.path()).unwrap();
    let ds: Arc<dyn WorldDataset> = Arc::new(open_world(dir.path()).unwrap().train);

    let vcfg = WorldVaeConfig::new(4, 4).with_base_channels(8).with_groups(4);
    let mut vae_f16 = WorldVae::new(vcfg.clone(), &mut Rng::seed(7102)).unwrap();
    vae_f16.to_device(gpu_dev).unwrap();
    vae_f16.to_dtype(DType::F16).unwrap();
    let cache = Arc::new(LatentEpisodeCache::build(ds.as_ref(), &vae_f16, [128, 128], 2).unwrap());
    assert_eq!(cache.vae_dtype(), DType::F16);

    let mcfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [128, 128],
        3,
        2,
        WorldActionConfig::Discrete { num_actions: 9 },
    )
    .with_latent(4, 4);
    let tcfg = OmniTrainConfig {
        mode: OmniTrainMode::WorldSelfSupervised,
        epochs: 1,
        batch_size: 2,
        val_every: 0,
        use_ema: false,
        seed: 7103,
        device: Device::Cpu,
        ..OmniTrainConfig::default()
    };

    // 1. Reject F16 cache paired with F16 VAE.
    let m1 = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(7104)).unwrap();
    let err_f16 = match OmniTrainer::new_latent_from_cache(
        m1,
        vae_f16,
        cache.clone(),
        None,
        None,
        tcfg.clone(),
        None,
    ) {
        Ok(_) => panic!("F16-encoded LatentEpisodeCache must be rejected"),
        Err(e) => e.to_string(),
    };
    assert!(err_f16.contains("F32-encoded"), "unexpected error for F16 cache + F16 VAE: {err_f16}");

    // 2. Reject F16 cache even when the same VAE is promoted back to F32 (fingerprints still match!).
    let mut vae_promoted = WorldVae::new(vcfg, &mut Rng::seed(7102)).unwrap();
    vae_promoted.to_dtype(DType::F16).unwrap();
    vae_promoted.to_dtype(DType::F32).unwrap();
    let m2 = FoloOmniModel::new(mcfg, &mut Rng::seed(7105)).unwrap();
    let err_f32 = match OmniTrainer::new_latent_from_cache(m2, vae_promoted, cache, None, None, tcfg, None) {
        Ok(_) => panic!("F16-encoded cache must be rejected even with promoted F32 VAE"),
        Err(e) => e.to_string(),
    };
    assert!(err_f32.contains("F32-encoded"), "unexpected error for F16 cache + promoted F32 VAE: {err_f32}");
}

#[test]
fn standalone_steps_enforce_aux_reattach_augment_match_and_cadence() {
    let wdir = TestDir::new("omni-r2-step-aux-world");
    let vdir = TestDir::new("omni-r2-step-aux-vis");
    let rdir = TestDir::new("omni-r2-step-aux-run");
    let world_ds = make_arena_world_ds(&wdir, 2, 6, false, 7201);

    let synth = SyntheticConfig { images: 4, imgsz: 32, seed: 7202, ..Default::default() };
    write_yolo(&synth, vdir.path(), ImageFormat::Png).unwrap();
    let loaded = open(vdir.path()).unwrap();
    let vis_ds: Arc<dyn Dataset> = Arc::new(loaded.split(Split::Train).clone());

    let mcfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        loaded.classes.len(),
        2,
        WorldActionConfig::Discrete { num_actions: 9 },
    )
    .with_class_names(loaded.classes.clone())
    .with_reward_done(false);
    let tcfg = OmniTrainConfig {
        mode: OmniTrainMode::WorldSelfSupervised,
        epochs: 2,
        batch_size: 2,
        lr0: 1e-3,
        warmup_epochs: 0.0,
        use_ema: false,
        val_every: 0,
        aux_vision_every: 2,
        aux_vision_weight: 0.5,
        seed: 7203,
        device: Device::Cpu,
        ..OmniTrainConfig::default()
    };

    let saved_aug = Some(AugmentConfig { mosaic: 0.5, ..AugmentConfig::default() });
    let model = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(7204)).unwrap();
    let mut trainer =
        OmniTrainer::new_world(model, world_ds.clone(), None, tcfg.clone(), Some(rdir.path().to_path_buf()))
            .unwrap()
            .with_aux_vision_dataset(vis_ds.clone(), saved_aug)
            .unwrap();
    trainer.train_epoch(0, None).unwrap();
    let ckpt_path = rdir.path().join("weights").join("last.folo");
    trainer.save_checkpoint(&ckpt_path, 1).unwrap();

    // Prepare a valid world batch and vision batch.
    let w_loader = SequenceLoader::new(
        world_ds.clone(),
        SequenceLoaderConfig {
            batch_size: 2,
            context_len: mcfg.context_len,
            rollout_len: 1,
            size: [32, 32],
            normalize: FrameNormalize::NegOneToOne,
            shuffle: false,
            seed: 7205,
            start_padding: StartPadding::RepeatFirst,
            sampling: WindowSampling::AllWindows,
            workers: 0,
            load_boxes: false,
            ..SequenceLoaderConfig::default()
        },
    )
    .unwrap();
    let w_batch = w_loader.epoch(0).next().unwrap().unwrap();
    let v_loader = DataLoader::new(
        vis_ds.clone(),
        LoaderConfig { batch_size: 2, imgsz: 32, workers: 0, augment: None, ..LoaderConfig::default() },
    )
    .unwrap();
    let v_batch = v_loader.epoch(0).next().unwrap().unwrap();

    // 1. Resumed co-trained trainer without reattachment must reject BOTH standalone step APIs.
    let mut unattached = OmniTrainer::resume(&ckpt_path, world_ds.clone(), None, None).unwrap();
    let before_bits = snapshot_param_bits(unattached.model());
    assert!(
        unattached.step_world_batch(&w_batch).is_err(),
        "step_world_batch must reject resumed co-trained checkpoint until aux dataset is reattached"
    );
    assert!(
        unattached.step_vision_batch(&v_batch).is_err(),
        "step_vision_batch must reject resumed co-trained checkpoint until aux dataset is reattached"
    );
    assert_eq!(before_bits, snapshot_param_bits(unattached.model()));

    // 2. Reattaching with mismatched `augment` (None vs Some(saved_aug)) must be rejected.
    let mismatch_res = OmniTrainer::resume(&ckpt_path, world_ds.clone(), None, None)
        .unwrap()
        .with_aux_vision_dataset(vis_ds.clone(), None);
    assert!(mismatch_res.is_err(), "with_aux_vision_dataset must reject mismatched augment config on resume");

    // 3. Standalone `step_world_batch` honors `aux_vision_every = 2` cadence cleanly:
    // step 1 matches a non-aux trainer bitwise; step 2 fires aux vision and diverges.
    let m_aux = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(7206)).unwrap();
    let m_plain = FoloOmniModel::new(mcfg, &mut Rng::seed(7206)).unwrap();
    let mut t_aux = OmniTrainer::new_world(m_aux, world_ds.clone(), None, tcfg.clone(), None)
        .unwrap()
        .with_aux_vision_dataset(vis_ds, None)
        .unwrap();
    let mut t_plain = OmniTrainer::new_world(m_plain, world_ds, None, tcfg, None).unwrap();

    t_aux.step_world_batch(&w_batch).unwrap();
    t_plain.step_world_batch(&w_batch).unwrap();
    assert_eq!(
        snapshot_param_bits(t_aux.model()),
        snapshot_param_bits(t_plain.model()),
        "step 1 of aux_vision_every=2 must not run aux vision yet"
    );

    t_aux.step_world_batch(&w_batch).unwrap();
    t_plain.step_world_batch(&w_batch).unwrap();
    assert_ne!(
        snapshot_param_bits(t_aux.model()),
        snapshot_param_bits(t_plain.model()),
        "step 2 of aux_vision_every=2 must co-accumulate an auxiliary vision batch"
    );
}
