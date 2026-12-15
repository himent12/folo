//! PR-11 sample-efficiency integration tests:
//! - Detector pseudo-labeling pipeline (`FoloV2Model` & `FoloOmniModel` teachers, temporal IoU
//!   consistency filter, passive import → pseudo-label → `Joint` 1-epoch smoke).
//! - Stage-safe `vision_transfer` (zero cross-stage mismatches, `LazyAlignHead` → `OmniDetectHead`
//!   transfer, folded BN bias preserved into paired `ConvGnSilu` `GroupNorm` beta).
//! - Parameter-efficient `OmniAdaptScope` (`DynamicsNormAndBridges`, `DynamicsAndBridgesOnly`,
//!   `BridgesAndHeadOnly`) bitwise freezing and bit-exact checkpoint resume.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use folo_api::OmniTrainMode;
use folo_core::rng::Rng;
use folo_core::{Device, Tensor, no_grad};
use folo_data::world::{
    FrameBox, WorldDataset, WorldImportConfig, WorldSynthConfig, import_frames_passive, open_world,
    write_world_synth,
};
use folo_data::{Image, ImageFormat, write_image};
use folo_nn::Module;
use folo_nn::io::ModelConfig;
use folo_omni::{
    FoloOmniModel, OmniAdaptScope, OmniModelConfig, OmniScale, OmniTrainConfig, OmniTrainer,
    PseudoLabelConfig, PseudoLabelTeacher, filter_temporal_boxes, pseudo_label_world_dataset,
    transfer_from_world_or_vision,
};
use folo_test_support::TestDir;
use folo_vision::model::FoloModel;
use folo_vision::model::v2::{FoloV2Config, FoloV2Model};
use folo_world::{OdeSolver, SampleConfig, WorldActionConfig, WorldOptimizerChoice};

fn tensor_bits_map(m: &dyn Module) -> BTreeMap<String, Vec<u32>> {
    m.named_parameters()
        .into_iter()
        .map(|(n, t)| (n, t.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect()))
        .collect()
}

fn tensor_f32(m: &dyn Module, name: &str) -> Vec<f32> {
    m.named_tensors()
        .into_iter()
        .find(|nt| nt.name == name)
        .unwrap_or_else(|| panic!("missing tensor `{name}`"))
        .tensor
        .to_vec::<f32>()
        .unwrap()
}

fn write_synthetic_frame(path: &Path, phase: u8) {
    let mut img = Image::new(32, 32, [20, 30, 40]);
    let ox = ((phase as i64 * 3) % 16) + 4;
    let oy = ((phase as i64 * 2) % 14) + 4;
    img.fill_rect(ox, oy, ox + 10, oy + 10, [220, 80, 40]);
    write_image(&img, path, ImageFormat::Png).unwrap();
}

fn perturb_bn_and_gamma(m: &dyn Module, seed: u64) {
    let mut rng = Rng::seed(seed);
    let _ng = no_grad();
    for nt in m.named_tensors() {
        let len = nt.tensor.numel();
        let vals: Option<Vec<f32>> = if nt.name.ends_with(".bn.weight") {
            Some((0..len).map(|i| if i % 2 == 0 { 0.7 } else { -1.2 } + 0.1 * rng.next_f32()).collect())
        } else if nt.name.ends_with(".bn.bias") {
            Some((0..len).map(|_| 0.2 + (rng.next_f32() - 0.5) * 0.8).collect())
        } else if nt.name.ends_with(".bn.running_mean") {
            Some((0..len).map(|_| (rng.next_f32() - 0.5) * 1.1).collect())
        } else if nt.name.ends_with(".bn.running_var") {
            Some((0..len).map(|_| 0.25 + rng.next_f32() * 2.0).collect())
        } else if nt.name.ends_with(".gamma_id") {
            Some((0..len).map(|i| 0.4 + (i % 4) as f32 * 0.3).collect())
        } else {
            None
        };
        if let Some(v) = vals {
            nt.tensor.copy_from(&Tensor::from_vec(v, nt.tensor.dims()).unwrap()).unwrap();
        }
    }
}

#[test]
fn pseudo_label_v2_omni_temporal_filter_and_joint_smoke() {
    // 1. Temporal IoU filter drops a 1-frame synthetic false-positive flicker while keeping a persistent track.
    let persistent = |x: f32| FrameBox { class_id: 0, cx: x, cy: 0.5, w: 0.24, h: 0.24 };
    let flicker_fp = FrameBox { class_id: 1, cx: 0.85, cy: 0.15, w: 0.12, h: 0.12 };
    let seq = vec![
        vec![persistent(0.30)],
        vec![persistent(0.32)],
        vec![persistent(0.34), flicker_fp],
        vec![persistent(0.36)],
        vec![persistent(0.38)],
    ];
    let (filtered, dropped) = filter_temporal_boxes(&seq, 0.35, 1);
    assert_eq!(dropped, 1, "single-frame FP flicker must be rejected");
    assert_eq!(filtered[2], vec![persistent(0.34)]);
    for (t, f) in filtered.iter().enumerate() {
        assert_eq!(f.len(), 1, "persistent track must survive at frame {t}");
    }

    // 2. Passive raw frames -> import_frames_passive -> FoloV2Model teacher pseudo-label -> Joint 1-epoch smoke.
    let raw_dir = TestDir::new("p11-passive-raw");
    let ds_dir = TestDir::new("p11-passive-ds");
    for ep in 0..2 {
        let ep_dir = raw_dir.path().join(format!("clip_{ep}"));
        std::fs::create_dir_all(&ep_dir).unwrap();
        for fi in 0..4u8 {
            write_synthetic_frame(&ep_dir.join(format!("frame_{fi:03}.png")), ep as u8 * 7 + fi);
        }
    }
    let imp = import_frames_passive(
        raw_dir.path(),
        ds_dir.path(),
        &WorldImportConfig { val_fraction: 0.0, test_fraction: 0.0, ..WorldImportConfig::default() },
    )
    .unwrap();
    assert_eq!(imp.episodes, [2, 0, 0]);
    assert!(imp.inferred_flip_action_map.is_some());

    let mut v2 = FoloV2Model::with_rng(FoloV2Config::new("n", 3).unwrap(), &mut Rng::seed(701)).unwrap();
    v2.set_classes(vec!["agent".into(), "target".into(), "wall".into()]).unwrap();
    v2.set_imgsz(64);
    {
        // Lift P3 cls bias prior from -8.25 (untrained background prior) to simulate a trained teacher.
        let _ng = no_grad();
        let b = v2.head.levels[0].cls_branch.out.bias.as_ref().unwrap();
        b.copy_from(&Tensor::from_vec(vec![0.8f32; b.numel()], b.dims()).unwrap()).unwrap();
    }
    let pl_cfg = PseudoLabelConfig {
        conf_threshold: 0.35,
        iou_threshold: 0.55,
        max_boxes_per_frame: 4,
        min_box_area_frac: 0.0,
        temporal_iou_confirm: 0.0,
        temporal_window: 1,
        device: Device::Cpu,
    };
    let rep_v2 =
        pseudo_label_world_dataset(ds_dir.path(), PseudoLabelTeacher::Vision(v2.into()), &pl_cfg).unwrap();
    assert_eq!(rep_v2.splits_written, vec!["train"]);
    assert_eq!(rep_v2.episodes_processed, 2);
    assert_eq!(rep_v2.frames_processed, 8);
    assert_eq!(rep_v2.classes, vec!["agent", "target", "wall"]);
    assert_eq!(rep_v2.raw_boxes, rep_v2.kept_boxes + rep_v2.temporal_filtered_boxes);
    assert!(rep_v2.kept_boxes > 0, "expected FoloV2Model teacher to emit pseudo-label boxes");

    // Open the pseudo-labeled passive dataset and run a 1-epoch Joint OmniTrainer smoke test.
    let loaded = open_world(ds_dir.path()).unwrap();
    let sidecar = loaded.train.load_boxes().unwrap().expect("train_boxes.json present");
    assert_eq!(sidecar.classes, vec!["agent", "target", "wall"]);
    assert_eq!(sidecar.episodes.len(), 2);

    let mcfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        3,
        2,
        WorldActionConfig::Discrete { num_actions: 1 },
    )
    .with_class_names(vec!["agent".into(), "target".into(), "wall".into()])
    .with_reward_done(false);
    let tcfg = OmniTrainConfig {
        mode: OmniTrainMode::Joint,
        epochs: 1,
        batch_size: 2,
        warmup_epochs: 0.0,
        use_ema: false,
        val_every: 0,
        terminal_oversample: 1,
        sample: SampleConfig::new(OdeSolver::Euler, 1),
        seed: 702,
        device: Device::Cpu,
        ..OmniTrainConfig::default()
    };
    let mut trainer = OmniTrainer::new_world(
        FoloOmniModel::new(mcfg, &mut Rng::seed(703)).unwrap(),
        Arc::new(loaded.train),
        None,
        tcfg,
        None,
    )
    .unwrap();
    let ep0 = trainer.train_epoch(0, None).unwrap().expect("epoch report");
    assert!(ep0.train_loss.total.is_finite() && ep0.train_loss.flow > 0.0 && ep0.train_loss.det > 0.0);

    // 3. FoloOmniModel teacher pseudo-labeling + temporal confirmation path.
    let omni_ds_dir = TestDir::new("p11-omni-teacher-ds");
    write_world_synth(
        &WorldSynthConfig {
            environment: "arena".into(),
            episodes: 2,
            val_fraction: 0.5,
            resolution: [32, 32],
            max_steps: 3,
            seed: 704,
            include_boxes: false,
            ..WorldSynthConfig::default()
        },
        omni_ds_dir.path(),
    )
    .unwrap();
    let teacher_cfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        2,
        2,
        WorldActionConfig::Discrete { num_actions: 9 },
    )
    .with_class_names(vec!["player".into(), "star".into()]);
    let teacher_omni = FoloOmniModel::new(teacher_cfg, &mut Rng::seed(705)).unwrap();
    {
        let _ng = no_grad();
        let b = teacher_omni.detect_head.levels[0].cls_branch.out.bias.as_ref().unwrap();
        b.copy_from(&Tensor::from_vec(vec![0.8f32; b.numel()], b.dims()).unwrap()).unwrap();
    }
    let pl_omni_cfg = PseudoLabelConfig {
        conf_threshold: 0.35,
        iou_threshold: 0.55,
        max_boxes_per_frame: 4,
        temporal_iou_confirm: 0.1,
        temporal_window: 1,
        ..PseudoLabelConfig::default()
    };
    let rep_omni = pseudo_label_world_dataset(
        omni_ds_dir.path(),
        PseudoLabelTeacher::Omni(Box::new(teacher_omni)),
        &pl_omni_cfg,
    )
    .unwrap();
    assert_eq!(rep_omni.splits_written, vec!["train", "val"]);
    assert_eq!(rep_omni.episodes_processed, 2);
    assert_eq!(rep_omni.frames_processed, 8);
    assert!(rep_omni.raw_boxes > 0, "expected FoloOmniModel teacher to emit pseudo-label boxes");
    assert_eq!(rep_omni.raw_boxes, rep_omni.kept_boxes + rep_omni.temporal_filtered_boxes);
    let loaded_omni = open_world(omni_ds_dir.path()).unwrap();
    assert!(loaded_omni.train.load_boxes().unwrap().is_some());
    assert!(loaded_omni.val.load_boxes().unwrap().is_some());
}

#[test]
fn vision_transfer_is_stage_safe_transfers_lazy_align_head_and_preserves_bn_bias() {
    let dir = TestDir::new("p11-vision-transfer");

    // 1. FoloModel v1 (folo-n) -> TinyTest: stride-2 backbone.stem & stride-4 stage2 must NOT match stride-1 stem!
    let v1 = FoloModel::with_rng(ModelConfig::new("n", 4).unwrap(), &mut Rng::seed(801)).unwrap();
    perturb_bn_and_gamma(&v1, 802);
    let v1_path = dir.path().join("v1.folo");
    v1.save(&v1_path).unwrap();

    let tiny = FoloOmniModel::new(
        OmniModelConfig::new(
            OmniScale::TinyTest,
            [32, 32],
            4,
            2,
            WorldActionConfig::Discrete { num_actions: 4 },
        ),
        &mut Rng::seed(803),
    )
    .unwrap();
    let tiny_before = tensor_bits_map(&tiny);
    let rep_v1 = transfer_from_world_or_vision(&tiny, &v1_path).unwrap();
    for forbidden in [
        "encoder.stem_conv.conv.weight",
        "encoder.stem_res.conv1.weight",
        "encoder.stem_res.conv2.weight",
        "encoder.stage2.conv1.weight",
        "encoder.stage2.conv2.weight",
    ] {
        assert!(
            !rep_v1.loaded_names.iter().any(|n| n == forbidden),
            "cross-stage transfer must not touch `{forbidden}` (loaded={:?})",
            rep_v1.loaded_names
        );
        assert_eq!(
            tensor_bits_map(&tiny)[forbidden],
            tiny_before[forbidden],
            "cross-stage tensor `{forbidden}` mutated"
        );
    }

    // 2. FoloV2Model (folo2-n, iou_head=true) -> Omni Nano (same nc=4, iou_head=true):
    //    verifies stage safety, LazyAlignHead -> OmniDetectHead transfer, unfused==fused parity,
    //    direct Conv2d bias transfer on out/iou_out, and GroupNorm `{weight, bias}` left untouched
    //    (preventing folded BN bias from double-subtracting BN running_mean after GroupNorm).
    let v2_cfg = FoloV2Config::new("n", 4).unwrap().with_iou_head(true).with_spd_stem(false);
    let v2_u = FoloV2Model::with_rng(v2_cfg, &mut Rng::seed(804)).unwrap();
    perturb_bn_and_gamma(&v2_u, 805);
    let v2_f = v2_u.fused_eval_clone().unwrap();
    let (v2_up, v2_fp) = (dir.path().join("v2_u.folo"), dir.path().join("v2_f.folo"));
    v2_u.save(&v2_up).unwrap();
    v2_f.save(&v2_fp).unwrap();

    let nano_cfg =
        OmniModelConfig::new(OmniScale::Nano, [64, 64], 4, 2, WorldActionConfig::Discrete { num_actions: 4 })
            .with_iou_head(true);
    let o_u = FoloOmniModel::new(nano_cfg.clone(), &mut Rng::seed(806)).unwrap();
    let o_f = FoloOmniModel::new(nano_cfg.clone(), &mut Rng::seed(806)).unwrap();
    let nano_before = tensor_bits_map(&o_u);

    let rep_u = transfer_from_world_or_vision(&o_u, &v2_up).unwrap();
    let rep_f = transfer_from_world_or_vision(&o_f, &v2_fp).unwrap();
    assert_eq!(rep_u.loaded_names, rep_f.loaded_names);
    assert!(
        rep_u.loaded >= 24,
        "expected LazyAlignHead + backbone/neck transfer to match >= 24 tensors on folo2-n -> Nano, got {}",
        rep_u.loaded
    );

    // Zero cross-stage contamination: stride-1 stem_conv/stem_res and stride-4 stage2 untouched.
    for forbidden in
        ["encoder.stem_conv.conv.weight", "encoder.stem_res.conv1.weight", "encoder.stage2.conv1.weight"]
    {
        assert!(
            !rep_u.loaded_names.iter().any(|n| n == forbidden),
            "unexpected cross-stage match `{forbidden}`"
        );
        assert_eq!(tensor_bits_map(&o_u)[forbidden], nano_before[forbidden]);
    }

    // LazyAlignHead -> OmniDetectHead transferred weights + direct Conv2d output biases + IoU heads.
    for expected in [
        "encoder.down5.conv.weight",
        "neck.td4_proj.conv.weight",
        "detect_head.box.p3.conv1.conv.weight",
        "detect_head.box.p3.out.weight",
        "detect_head.box.p3.out.bias",
        "detect_head.box.p3.iou_out.weight",
        "detect_head.box.p3.iou_out.bias",
        "detect_head.box.p4.conv0.conv.weight",
        "detect_head.box.p5.conv0.conv.weight",
        "detect_head.cls.p3.conv1.conv.weight",
        "detect_head.cls.p3.out.weight",
        "detect_head.cls.p3.out.bias",
        "detect_head.cls.p4.conv1.conv.weight",
        "detect_head.cls.p5.conv1.conv.weight",
    ] {
        assert!(
            rep_u.loaded_names.iter().any(|n| n == expected),
            "expected `{expected}` to transfer from folo2-n LazyAlignHead/backbone/neck"
        );
    }

    // Unfused vs fused transfer matches elementwise within 1e-4, and direct head output biases match.
    for name in &rep_u.loaded_names {
        let vu = tensor_f32(&o_u, name);
        let vf = tensor_f32(&o_f, name);
        assert!(
            vu.iter().zip(&vf).all(|(a, b)| (a - b).abs() < 1e-4),
            "unfused vs fused transfer mismatch on `{name}`"
        );
    }
    let want_cls_out_bias = tensor_f32(&v2_f, "head.cls.p3.out.bias");
    let got_cls_out_bias = tensor_f32(&o_u, "detect_head.cls.p3.out.bias");
    assert!(want_cls_out_bias.iter().zip(&got_cls_out_bias).all(|(a, b)| (a - b).abs() < 1e-4));

    // GroupNorm gammas AND betas (`*.norm.weight`, `*.norm.bias`) must remain untouched at init.
    for (n, bv) in &nano_before {
        if n.ends_with(".norm.weight")
            || n.ends_with(".norm.bias")
            || n.ends_with(".norm1.weight")
            || n.ends_with(".norm1.bias")
            || n.ends_with(".norm2.weight")
            || n.ends_with(".norm2.bias")
        {
            assert_eq!(&tensor_bits_map(&o_u)[n], bv, "GroupNorm param `{n}` must stay untouched");
        }
    }

    // 3. Strongly non-zero BN running_mean (+2.0, var=0.04, beta=0.0 -> folded bias ~ -10.0) must
    //    NOT double-subtract into ConvGnSilu GroupNorm beta and saturate SiLU to dead ~0 outputs.
    {
        let _ng = no_grad();
        let mut bn_shifted = FoloV2Model::with_rng(
            FoloV2Config::new("n", 4).unwrap().with_iou_head(true).with_spd_stem(false),
            &mut Rng::seed(807),
        )
        .unwrap();
        for nt in bn_shifted.named_tensors() {
            if nt.name == "backbone.down5.bn.running_mean" {
                nt.tensor
                    .copy_from(&Tensor::from_vec(vec![2.0f32; nt.tensor.numel()], nt.tensor.dims()).unwrap())
                    .unwrap();
            } else if nt.name == "backbone.down5.bn.running_var" {
                nt.tensor
                    .copy_from(&Tensor::from_vec(vec![0.04f32; nt.tensor.numel()], nt.tensor.dims()).unwrap())
                    .unwrap();
            } else if nt.name == "backbone.down5.bn.bias" {
                nt.tensor
                    .copy_from(&Tensor::from_vec(vec![0.0f32; nt.tensor.numel()], nt.tensor.dims()).unwrap())
                    .unwrap();
            }
        }
        let shifted_p = dir.path().join("v2_bn_shifted.folo");
        bn_shifted.save(&shifted_p).unwrap();
        let o_s = FoloOmniModel::new(nano_cfg.clone(), &mut Rng::seed(808)).unwrap();
        let _ = transfer_from_world_or_vision(&o_s, &shifted_p).unwrap();
        // Run encoder forward on unit positive input; down5 (p5) must stay healthy (not collapsed near 0).
        let x = Tensor::randn([1, 3, 64, 64], 0.5, 0.5, &mut Rng::seed(809));
        let pyr = o_s.encoder.forward(&x).unwrap();
        let p5_vals = pyr.p5.to_vec::<f32>().unwrap();
        let max_pos = p5_vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert!(
            max_pos > 0.25,
            "ConvGnSilu p5 activations collapsed after BN transfer (max={max_pos}); GroupNorm beta must not receive folded -k*mu"
        );
        let _ = &mut bn_shifted;
    }

    // 4. Semantic head guards:
    //    (a) Different ordered class_names skips `cls.*.out` while still transferring `box.*` & `iou_out`.
    //    (b) Latent-space model (`effective_downsample > 1`) skips all `detect_head.*` transfers.
    let v2_named_p = dir.path().join("v2_named.folo");
    let v2_named = FoloV2Model::with_rng(
        FoloV2Config::new("n", 2).unwrap().with_iou_head(true).with_spd_stem(false),
        &mut Rng::seed(810),
    )
    .unwrap();
    let v2_named_meta = folo_nn::io::Metadata::new(
        folo_nn::io::FileKind::Weights,
        v2_named.config().to_model_config().unwrap(),
        vec!["player".into(), "wall".into()],
        64,
    )
    .unwrap();
    folo_nn::io::save_weights(&v2_named_p, &v2_named_meta, &v2_named).unwrap();
    let o_swapped = FoloOmniModel::new(
        OmniModelConfig::new(OmniScale::Nano, [64, 64], 2, 2, WorldActionConfig::Discrete { num_actions: 4 })
            .with_iou_head(true)
            .with_class_names(vec!["wall".into(), "player".into()]),
        &mut Rng::seed(811),
    )
    .unwrap();
    let rep_swapped = transfer_from_world_or_vision(&o_swapped, &v2_named_p).unwrap();
    assert!(
        !rep_swapped.loaded_names.iter().any(|n| n.starts_with("detect_head.cls.") && n.contains(".out.")),
        "mismatched class order must skip cls.*.out, got {:?}",
        rep_swapped.loaded_names
    );
    assert!(
        rep_swapped.loaded_names.iter().any(|n| n == "detect_head.box.p3.out.weight"),
        "box.*.out must still transfer when class order differs"
    );

    let o_latent = FoloOmniModel::new(
        OmniModelConfig::new(
            OmniScale::Nano,
            [128, 128],
            4,
            2,
            WorldActionConfig::Discrete { num_actions: 4 },
        )
        .with_latent(4, 4)
        .with_iou_head(true),
        &mut Rng::seed(812),
    )
    .unwrap();
    if let Ok(rep_lat) = transfer_from_world_or_vision(&o_latent, &v2_up) {
        assert!(
            !rep_lat.loaded_names.iter().any(|n| n.starts_with("detect_head.")),
            "latent-space model with stride mismatch must skip detect_head.* transfer, got {:?}",
            rep_lat.loaded_names
        );
    }
}

#[test]
fn adapt_scope_bitwise_freezes_excluded_params_and_resumes_bit_exactly() {
    let ds_dir = TestDir::new("p11-adapt-ds");
    write_world_synth(
        &WorldSynthConfig {
            environment: "arena".into(),
            episodes: 2,
            val_fraction: 0.0,
            resolution: [32, 32],
            max_steps: 4,
            seed: 901,
            include_boxes: true,
            ..WorldSynthConfig::default()
        },
        ds_dir.path(),
    )
    .unwrap();
    let ds: Arc<dyn WorldDataset> = Arc::new(open_world(ds_dir.path()).unwrap().train);

    let mcfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        4,
        2,
        WorldActionConfig::Discrete { num_actions: 9 },
    )
    .with_reward_done(true)
    .with_object_prior(true)
    .with_predictive_fusion(true);

    // Check parameter count fraction on Nano for DynamicsNormAndBridges (~10-25% of params).
    let nano = FoloOmniModel::new(
        OmniModelConfig::new(OmniScale::Nano, [64, 64], 4, 2, WorldActionConfig::Discrete { num_actions: 9 }),
        &mut Rng::seed(902),
    )
    .unwrap();
    let (mut peft_n, mut total_n) = (0usize, 0usize);
    for (n, p) in nano.named_parameters() {
        total_n += p.numel();
        if OmniAdaptScope::DynamicsNormAndBridges.trains_param(&n) {
            peft_n += p.numel();
        }
    }
    let frac = peft_n as f64 / total_n as f64;
    assert!(
        (0.05..=0.30).contains(&frac),
        "expected DynamicsNormAndBridges to train ~10-25% of Nano params, got {:.1}% ({peft_n}/{total_n})",
        frac * 100.0
    );

    // Bitwise-freeze verification for DynamicsNormAndBridges, DynamicsAndBridgesOnly, and
    // BridgesAndHeadOnly (also covering MuSgd optimizer on BridgesAndHeadOnly).
    for (scope, opt) in [
        (OmniAdaptScope::DynamicsNormAndBridges, WorldOptimizerChoice::AdamW),
        (OmniAdaptScope::DynamicsAndBridgesOnly, WorldOptimizerChoice::AdamW),
        (OmniAdaptScope::BridgesAndHeadOnly, WorldOptimizerChoice::MuSgd),
    ] {
        let model = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(903)).unwrap();
        let before = tensor_bits_map(&model);
        let tcfg = OmniTrainConfig {
            mode: OmniTrainMode::Joint,
            epochs: 2,
            batch_size: 2,
            optimizer: opt,
            lr0: 2e-3,
            warmup_epochs: 0.0,
            adapt_scope: scope,
            use_ema: false,
            val_every: 0,
            terminal_oversample: 1,
            sample: SampleConfig::new(OdeSolver::Euler, 1),
            seed: 904,
            device: Device::Cpu,
            ..OmniTrainConfig::default()
        };
        let mut trainer = OmniTrainer::new_world(model, ds.clone(), None, tcfg, None).unwrap();
        let sum = trainer.run(None, None).unwrap();
        assert_eq!(sum.epochs_completed, 2);
        let trained = trainer.into_model();
        let after = tensor_bits_map(&trained);

        let mut frozen_checked = 0usize;
        let mut updated_count = 0usize;
        for (name, bv) in &before {
            if scope.trains_param(name) {
                if &after[name] != bv {
                    updated_count += 1;
                }
            } else {
                assert_eq!(&after[name], bv, "scope {scope:?}: frozen parameter `{name}` changed!");
                frozen_checked += 1;
            }
        }
        assert!(frozen_checked > 20, "scope {scope:?}: expected many frozen params, got {frozen_checked}");
        assert!(
            updated_count > 5,
            "scope {scope:?}: expected trainable params to update, got {updated_count}"
        );
    }

    // Bit-exact checkpoint resume under OmniAdaptScope::DynamicsNormAndBridges.
    let run_dir = TestDir::new("p11-adapt-resume");
    let base_cfg = OmniTrainConfig {
        mode: OmniTrainMode::Joint,
        epochs: 2,
        batch_size: 2,
        lr0: 2e-3,
        warmup_epochs: 0.0,
        adapt_scope: OmniAdaptScope::DynamicsNormAndBridges,
        use_ema: true,
        val_every: 0,
        terminal_oversample: 1,
        sample: SampleConfig::new(OdeSolver::Euler, 1),
        seed: 905,
        device: Device::Cpu,
        ..OmniTrainConfig::default()
    };

    // Reference uninterrupted 2-epoch run.
    let mut ref_tr = OmniTrainer::new_world(
        FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(906)).unwrap(),
        ds.clone(),
        None,
        base_cfg.clone(),
        None,
    )
    .unwrap();
    ref_tr.run(None, None).unwrap();
    let ref_bits = tensor_bits_map(&ref_tr.into_model());

    // Split run: epoch 0 -> save checkpoint -> resume -> epoch 1.
    let mut split_tr = OmniTrainer::new_world(
        FoloOmniModel::new(mcfg, &mut Rng::seed(906)).unwrap(),
        ds.clone(),
        None,
        base_cfg,
        Some(run_dir.path().to_path_buf()),
    )
    .unwrap();
    split_tr.train_epoch(0, None).unwrap().unwrap();
    drop(split_tr);

    let mut resumed = OmniTrainer::resume(
        run_dir.path().join("weights/last.folo"),
        ds,
        None,
        Some(run_dir.path().to_path_buf()),
    )
    .unwrap();
    resumed.run(None, None).unwrap();
    let res_bits = tensor_bits_map(&resumed.into_model());
    assert_eq!(res_bits, ref_bits, "resumed DynamicsNormAndBridges run must be bit-exact");

    // Config guards: reject aux_vision co-training with frozen perception scopes, and reject
    // WorldSelfSupervised + BridgesAndHeadOnly when no bridge loss path is active.
    let no_prior_cfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        4,
        2,
        WorldActionConfig::Discrete { num_actions: 9 },
    )
    .with_object_prior(false);
    let mut bad_ws = OmniTrainConfig {
        mode: OmniTrainMode::WorldSelfSupervised,
        adapt_scope: OmniAdaptScope::BridgesAndHeadOnly,
        ..OmniTrainConfig::default()
    };
    bad_ws.objective.future_feat_weight = 0.0;
    assert!(bad_ws.validate(&no_prior_cfg).is_err());

    let bad_aux = OmniTrainConfig {
        mode: OmniTrainMode::Joint,
        adapt_scope: OmniAdaptScope::DynamicsAndBridgesOnly,
        aux_vision_every: 1,
        ..OmniTrainConfig::default()
    };
    assert!(bad_aux.validate(&no_prior_cfg).is_err());
}
