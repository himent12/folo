use std::sync::Arc;

use folo_api::OmniTrainMode;
use folo_core::Device;
use folo_core::rng::Rng;
use folo_data::synthetic::{SyntheticConfig, write_yolo};
use folo_data::{ImageFormat, Split, open};
use folo_nn::io::{BestState, CheckpointParts, FileKind, FileMetadata, save_checkpoint_any};
use folo_test_support::TestDir;
use folo_world::{OdeSolver, WorldActionConfig};

use crate::config::{OmniModelConfig, OmniScale};
use crate::io::OmniWeightsMeta;
use crate::model::FoloOmniModel;
use crate::objective::OmniObjectiveConfig;
use crate::train::{OmniTrainConfig, OmniTrainer};

use super::{OMNI_OBJECTIVE_REV, resolve_resumed_best};

#[test]
fn resolve_resumed_best_scopes_legacy_reset_to_affected_objectives() {
    let saved = BestState { epoch: 5, fitness: Some(-0.42) };
    let val_saved = BestState { epoch: 5, fitness: Some(32.5) };

    let joint = OmniTrainConfig { mode: OmniTrainMode::Joint, ..OmniTrainConfig::default() };
    let vision = OmniTrainConfig { mode: OmniTrainMode::VisionOnly, ..OmniTrainConfig::default() };
    let self_sup_no_ff = OmniTrainConfig {
        mode: OmniTrainMode::WorldSelfSupervised,
        objective: OmniObjectiveConfig { future_feat_weight: 0.0, ..OmniObjectiveConfig::default() },
        ..OmniTrainConfig::default()
    };
    let joint_t0_only = OmniTrainConfig {
        mode: OmniTrainMode::Joint,
        objective: OmniObjectiveConfig { t_zero_prob: 1.0, ..OmniObjectiveConfig::default() },
        ..OmniTrainConfig::default()
    };

    let base_mcfg = OmniModelConfig::default();
    let o2o_mcfg = OmniModelConfig { o2o_head: true, ..OmniModelConfig::default() };

    assert_eq!(resolve_resumed_best(saved, false, 1, &joint, &base_mcfg), BestState::default());
    assert_eq!(resolve_resumed_best(val_saved, true, 1, &joint, &base_mcfg), val_saved);
    assert_eq!(resolve_resumed_best(saved, false, 1, &vision, &base_mcfg), saved);
    assert_eq!(resolve_resumed_best(saved, false, 1, &self_sup_no_ff, &base_mcfg), saved);
    assert_eq!(resolve_resumed_best(saved, false, 1, &joint_t0_only, &base_mcfg), saved);
    assert_eq!(resolve_resumed_best(saved, false, OMNI_OBJECTIVE_REV, &joint, &base_mcfg), saved);
    // Rev 2 -> 3: VisionOnly + o2o_head validation fitness resets cleanly; non-o2o & rev 3 stay.
    assert_eq!(resolve_resumed_best(val_saved, true, 2, &vision, &o2o_mcfg), BestState::default());
    assert_eq!(resolve_resumed_best(val_saved, true, 2, &vision, &base_mcfg), val_saved);
    assert_eq!(resolve_resumed_best(val_saved, true, 3, &vision, &o2o_mcfg), val_saved);
    assert_eq!(resolve_resumed_best(saved, false, 2, &vision, &o2o_mcfg), saved);
}

#[test]
fn legacy_vision_only_resume_without_val_preserves_original_best_on_worse_epoch() {
    let ds_dir = TestDir::new("omni-legacy-vis-ds");
    let run_dir = TestDir::new("omni-legacy-vis-run");
    let synth_cfg = SyntheticConfig { images: 4, imgsz: 32, seed: 801, ..Default::default() };
    write_yolo(&synth_cfg, ds_dir.path(), ImageFormat::Png).unwrap();
    let loaded = open(ds_dir.path()).unwrap();
    let train_ds: Arc<dyn folo_data::Dataset> = Arc::new(loaded.split(Split::Train).clone());

    let mcfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        loaded.classes.len(),
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_class_names(loaded.classes.clone());
    let model = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(802)).unwrap();

    let cfg = OmniTrainConfig {
        mode: OmniTrainMode::VisionOnly,
        epochs: 2,
        batch_size: 4,
        lr0: 1e-3,
        weight_decay: 0.0,
        warmup_epochs: 0.0,
        use_ema: false,
        val_every: 0,
        seed: 803,
        device: Device::Cpu,
        ..OmniTrainConfig::default()
    };

    let mut trainer = OmniTrainer::new_vision(model, train_ds.clone(), None, cfg.clone(), None).unwrap();
    let rep1 = trainer.train_epoch(0, None).unwrap().expect("epoch 1 completed");
    assert!(rep1.train_loss.total > 1e-3, "expected positive det loss, got {}", rep1.train_loss.total);

    let wdir = run_dir.path().join("weights");
    std::fs::create_dir_all(&wdir).unwrap();
    let best_path = wdir.join("best.folo");
    let sentinel = b"LEGACY_BEST_SENTINEL";
    std::fs::write(&best_path, sentinel).unwrap();

    let ckpt_path = wdir.join("last.folo");
    let meta = OmniWeightsMeta::new(mcfg, OdeSolver::Euler, 4, None).unwrap();
    let mut cm = meta.to_custom_metadata(FileKind::Checkpoint, None).unwrap();
    cm.extra.insert("folo.omni.best_from_val".into(), "false".into());
    let train_json = serde_json::to_value(&cfg).unwrap();
    let legacy_best = BestState { epoch: 1, fitness: Some(-1e-6) };
    let nn_parts = CheckpointParts {
        model: &trainer.model,
        ema: None,
        optimizer: trainer.optimizer.as_ref(),
        schedule: &trainer.schedule,
        rng: &trainer.rng,
        epoch: 1,
        best: legacy_best,
        train_config: &train_json,
    };
    save_checkpoint_any(&ckpt_path, &FileMetadata::from(cm), &nn_parts).unwrap();
    drop(trainer);

    let mut resumed =
        OmniTrainer::resume_vision(&ckpt_path, train_ds, None, Some(run_dir.path().to_path_buf())).unwrap();
    let sum = resumed.run(None, None).unwrap();
    assert_eq!(sum.epoch_reports.len(), 1);
    assert!(
        !sum.epoch_reports[0].is_best,
        "worse resumed epoch on legacy VisionOnly checkpoint must not become best"
    );
    assert_eq!(sum.best_epoch, Some(1));
    assert_eq!(
        std::fs::read(&best_path).unwrap().as_slice(),
        sentinel,
        "legacy VisionOnly weights/best.folo must not be overwritten by a worse epoch"
    );
}
