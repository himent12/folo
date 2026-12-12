//! Non-square detector training, validation, resume and auxiliary image batches.

use std::sync::Arc;

use folo_api::OmniTrainMode;
use folo_core::rng::Rng;
use folo_data::world::{WorldDataset, WorldSynthConfig, open_world, write_world_synth};
use folo_data::{AugmentConfig, BBox, Dataset, Image, InMemoryDataset, Sample, Split};
use folo_test_support::TestDir;
use folo_world::WorldActionConfig;

use folo_omni::{FoloOmniModel, OmniBestMetric, OmniModelConfig, OmniScale, OmniTrainConfig, OmniTrainer};

fn make_mixed_aspect_vision_ds(split: Split) -> Arc<dyn Dataset> {
    let make = |w: u32, h: u32, rect: [u32; 4], cls: u32| {
        let mut img = Image::new(w, h, [20, 25, 30]);
        img.fill_rect(rect[0] as i64, rect[1] as i64, rect[2] as i64, rect[3] as i64, [230, 60, 40]);
        let b = BBox::from_pixel_xyxy(cls, rect.map(|v| v as f32), w, h);
        Sample { image: img, boxes: vec![b] }
    };
    let samples = vec![
        // A 16:9 image needs a narrow bar at each side for a 2:1 canvas.
        make(160, 90, [40, 20, 100, 70], 0),
        // 1:1 square source (pillarboxed into rectangular target)
        make(96, 96, [24, 24, 72, 72], 1),
        // Portrait source (pillarboxed into landscape target)
        make(64, 128, [16, 32, 48, 96], 0),
        // Ultrawide source (letterboxed top/bottom into target)
        make(192, 64, [48, 12, 144, 52], 1),
    ];
    Arc::new(InMemoryDataset { samples, classes: vec!["enemy".into(), "loot".into()], split })
}

/// Rectangular `VisionOnly` training + validation (`val_det_loss`, `val_map50`) + bit-exact CPU resume
/// at non-square `image_size = [128, 64]` across mixed source aspect ratios with full YOLO augmentations.
#[test]
fn rect_vision_only_train_val_and_bit_exact_resume() {
    let dir = TestDir::new("omni-rect-vision");
    let train_ds = make_mixed_aspect_vision_ds(Split::Train);
    let val_ds = make_mixed_aspect_vision_ds(Split::Val);

    let mcfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [128, 64], // [width, height]
        2,
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_class_names(vec!["enemy".into(), "loot".into()]);

    let aug = AugmentConfig {
        mosaic: 0.75,
        mixup: 0.25,
        copy_paste: 0.25,
        fliplr: 0.5,
        flipud: 0.25,
        degrees: 5.0,
        scale: 0.25,
        translate: 0.1,
        erasing_prob: 0.25,
        ..AugmentConfig::default()
    };
    let tcfg = OmniTrainConfig {
        mode: OmniTrainMode::VisionOnly,
        epochs: 2,
        batch_size: 2,
        val_every: 1,
        best_metric: OmniBestMetric::joint_balanced(),
        vision_augment: Some(aug),
        cache_ram: true,
        loader_workers: 2,
        seed: 4242,
        ..OmniTrainConfig::default()
    };

    // Uninterrupted 2-epoch reference run.
    let model_ref = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(11)).unwrap();
    let mut ref_trainer =
        OmniTrainer::new_vision(model_ref, train_ds.clone(), Some(val_ds.clone()), tcfg.clone(), None)
            .unwrap();
    let ref_summary = ref_trainer.run(None, None).unwrap();
    assert_eq!(ref_summary.epochs_completed, 2);
    assert!(ref_summary.final_train_loss.det.is_finite());
    assert!(ref_summary.epoch_reports[0].val_det_loss.is_some_and(f32::is_finite));
    assert!(ref_summary.epoch_reports[0].val_map50.is_some_and(f32::is_finite));

    // 1 epoch -> checkpoint -> resume_vision -> epoch 2 must match uninterrupted run bit-for-bit on CPU.
    let model_split = FoloOmniModel::new(mcfg, &mut Rng::seed(11)).unwrap();
    let mut split_trainer = OmniTrainer::new_vision(
        model_split,
        train_ds.clone(),
        Some(val_ds.clone()),
        OmniTrainConfig { epochs: 2, ..tcfg.clone() },
        Some(dir.path().to_path_buf()),
    )
    .unwrap();
    split_trainer.train_epoch(0, None).unwrap().unwrap();
    let ckpt = dir.path().join("weights").join("last.folo");
    assert!(ckpt.exists());

    let mut resumed = OmniTrainer::resume_vision_with_config(
        &ckpt,
        tcfg,
        train_ds,
        Some(val_ds),
        Some(dir.path().to_path_buf()),
    )
    .unwrap();
    let ep2 = resumed.train_epoch(1, None).unwrap().unwrap();
    assert_eq!(
        ep2.train_loss.det.to_bits(),
        ref_summary.epoch_reports[1].train_loss.det.to_bits(),
        "resumed rectangular VisionOnly epoch 2 must match uninterrupted run bit-for-bit"
    );
    assert_eq!(
        ep2.val_det_loss.unwrap().to_bits(),
        ref_summary.epoch_reports[1].val_det_loss.unwrap().to_bits()
    );
}

/// Rectangular `Joint` training with interleaved `with_aux_vision_dataset` at `[64, 32]`.
#[test]
fn rect_joint_with_aux_vision_co_training() {
    let dir = TestDir::new("omni-rect-aux");
    let synth = WorldSynthConfig {
        environment: "arena".into(),
        episodes: 2,
        val_fraction: 0.0,
        resolution: [64, 32],
        max_steps: 6,
        include_boxes: true,
        seed: 901,
        ..WorldSynthConfig::default()
    };
    write_world_synth(&synth, dir.path()).unwrap();
    let loaded = open_world(dir.path()).unwrap();
    let world_ds: Arc<dyn WorldDataset> = Arc::new(loaded.train);
    let sidecar = world_ds.load_boxes().unwrap().unwrap();
    let classes = sidecar.classes;

    // Static auxiliary vision dataset with matching classes & non-square source frames.
    let mut aux_img = Image::new(160, 90, [10, 10, 10]);
    aux_img.fill_rect(20, 10, 60, 50, [220, 40, 40]);
    let aux_ds: Arc<dyn Dataset> = Arc::new(InMemoryDataset {
        samples: vec![
            Sample { image: aux_img.clone(), boxes: vec![BBox::new(0, 0.25, 0.33, 0.25, 0.44)] },
            Sample { image: aux_img, boxes: vec![BBox::new(0, 0.5, 0.5, 0.2, 0.3)] },
        ],
        classes: classes.clone(),
        split: Split::Train,
    });

    let mcfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [64, 32],
        classes.len(),
        2,
        WorldActionConfig::from_action_space(world_ds.action_space()).unwrap(),
    )
    .with_class_names(classes);
    let tcfg = OmniTrainConfig {
        mode: OmniTrainMode::Joint,
        epochs: 1,
        batch_size: 2,
        aux_vision_every: 1,
        aux_vision_weight: 0.5,
        val_every: 0,
        seed: 902,
        ..OmniTrainConfig::default()
    };
    let model = FoloOmniModel::new(mcfg, &mut Rng::seed(19)).unwrap();
    let mut trainer = OmniTrainer::new_world(model, world_ds, None, tcfg, None)
        .unwrap()
        .with_aux_vision_dataset(aux_ds, Some(AugmentConfig { fliplr: 0.5, ..AugmentConfig::none() }))
        .unwrap();
    let rep = trainer.train_epoch(0, None).unwrap().unwrap();
    assert!(
        rep.train_loss.total.is_finite() && rep.train_loss.det.is_finite() && rep.train_loss.flow.is_finite()
    );
}
