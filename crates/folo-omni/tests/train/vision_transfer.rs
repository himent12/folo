//! Integration tests for pretrained `folo-vision` (`folo.task = "detect"`) warm-start transfer
//! into `FoloOmniModel` (`FoloModel` v1 unfused BN + custom `bn_eps` + fused + F16 + EMA
//! checkpoint, `FoloV2Model` v2 unfused WS-QARep with non-unit `gamma_id` + SPD stem + fused,
//! GroupNorm/head/dynamics preservation, finite forwards, incomplete/corrupt rejection, and
//! broadcast-view atomic rollback).

use std::collections::BTreeMap;

use folo_core::rng::Rng;
use folo_core::{Tensor, no_grad};
use folo_nn::io::{
    BestState, CheckpointParts, FileKind, FileMetadata, FloatDType, Metadata, ModelConfig, RngState,
    save_checkpoint_any, save_weights,
};
use folo_nn::optim::{AdamW, StandardGroups};
use folo_nn::{Conv2d, Conv2dConfig, DecayKind, LrSchedule, ModelEma, Module, TensorKind};
use folo_omni::{FoloOmniModel, OmniModelConfig, OmniScale, transfer_from_world_or_vision};
use folo_test_support::TestDir;
use folo_vision::model::FoloModel;
use folo_vision::model::v2::{FoloV2Config, FoloV2Model};
use folo_world::WorldActionConfig;

use crate::tiny_arena_model_cfg;

/// Perturb every BatchNorm `(weight, bias, running_mean, running_var)` and `WsQARepConv3x3`
/// `gamma_id` on `m` to non-trivial deterministic values so Conv+BN and identity-branch folding are
/// genuinely verified.
fn perturb_batchnorms_and_gamma(m: &dyn Module, seed: u64) {
    let mut rng = Rng::seed(seed);
    let _ng = no_grad();
    for nt in m.named_tensors() {
        let len = nt.tensor.numel();
        if nt.name.ends_with(".bn.weight") {
            let vals: Vec<f32> =
                (0..len).map(|i| if i % 2 == 0 { 0.7 } else { -1.3 } + 0.1 * rng.next_f32()).collect();
            nt.tensor.copy_from(&Tensor::from_vec(vals, nt.tensor.dims()).unwrap()).unwrap();
        } else if nt.name.ends_with(".bn.bias") {
            let vals: Vec<f32> = (0..len).map(|_| (rng.next_f32() - 0.5) * 0.8).collect();
            nt.tensor.copy_from(&Tensor::from_vec(vals, nt.tensor.dims()).unwrap()).unwrap();
        } else if nt.name.ends_with(".bn.running_mean") {
            let vals: Vec<f32> = (0..len).map(|_| (rng.next_f32() - 0.5) * 1.2).collect();
            nt.tensor.copy_from(&Tensor::from_vec(vals, nt.tensor.dims()).unwrap()).unwrap();
        } else if nt.name.ends_with(".bn.running_var") {
            let vals: Vec<f32> = (0..len).map(|_| 0.25 + rng.next_f32() * 2.5).collect();
            nt.tensor.copy_from(&Tensor::from_vec(vals, nt.tensor.dims()).unwrap()).unwrap();
        } else if nt.name.ends_with(".gamma_id") {
            let vals: Vec<f32> = (0..len).map(|i| 0.35 + (i % 5) as f32 * 0.35).collect();
            nt.tensor.copy_from(&Tensor::from_vec(vals, nt.tensor.dims()).unwrap()).unwrap();
        }
    }
}

/// Thin `Module` wrapper exposing a filtered subset of tensors from another module so tests can
/// construct real-metadata `.folo` files with targeted missing tensors.
struct FilteredTensors {
    entries: Vec<(String, Tensor, TensorKind)>,
}

impl FilteredTensors {
    fn from_module(m: &dyn Module, keep: impl Fn(&str) -> bool) -> Self {
        let entries = m
            .named_tensors()
            .into_iter()
            .filter(|nt| keep(&nt.name))
            .map(|nt| (nt.name, nt.tensor, nt.kind))
            .collect();
        Self { entries }
    }
}

impl Module for FilteredTensors {
    fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        for (name, tensor, kind) in &self.entries {
            f(name, tensor, *kind);
        }
    }
}

fn tensor_bits(m: &dyn Module) -> BTreeMap<String, Vec<u32>> {
    m.named_tensors()
        .into_iter()
        .map(|nt| (nt.name, nt.tensor.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect()))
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

fn is_untouched_category(name: &str) -> bool {
    name.contains(".norm.")
        || name.contains(".norm1.")
        || name.contains(".norm2.")
        || name.starts_with("encoder.p5_attn.")
        || name.starts_with("encoder.p5_rope.")
        || name.starts_with("detect_head.")
        || name.starts_with("dynamics.")
        || name.starts_with("predictive_gate.")
        || name.starts_with("object_prior.")
        || name.starts_with("future_adapter.")
}

fn assert_omni_forward_finite(model: &FoloOmniModel) {
    let _ng = no_grad();
    let cfg = model.config();
    let [w, h] = cfg.image_size;
    let c = cfg.latent_channels;
    let l = cfg.context_len;
    let mut rng = Rng::seed(1234);
    let x = Tensor::randn([1, c, h, w], 0.0, 0.5, &mut rng).clamp(-1.0, 1.0).unwrap();
    let (head, neck, cls_maps) = model.forward_vision(&x).unwrap();
    for (label, t) in [
        ("box_raw", &head.box_raw),
        ("cls_raw", &head.cls_raw),
        ("neck.n3", &neck.n3),
        ("neck.n4", &neck.n4),
        ("neck.n5", &neck.n5),
        ("cls3", &cls_maps[0]),
    ] {
        let vals = t.to_vec::<f32>().unwrap();
        assert!(vals.iter().all(|v| v.is_finite()), "non-finite values in {label}");
    }

    let ctx = Tensor::randn([1, c * l, h, w], 0.0, 0.5, &mut rng).clamp(-1.0, 1.0).unwrap();
    let t_v = Tensor::from_vec(vec![0.5f32], [1]).unwrap();
    let tau_v = Tensor::from_vec(vec![0.0f32], [1]).unwrap();
    let act = Tensor::from_vec(vec![0u32; l], [1, l]).unwrap();
    let out = model.predict_velocity_omni(&x, &ctx, &t_v, &tau_v, &act, None, None, true).unwrap();
    assert!(out.velocity.to_vec::<f32>().unwrap().iter().all(|v| v.is_finite()));
    let fp = out.future_pyramid.expect("future_pyramid emitted");
    assert!(fp.f3.to_vec::<f32>().unwrap().iter().all(|v| v.is_finite()));
}

#[test]
fn transfer_from_folo_v1_unfused_and_fused_folds_bn_and_preserves_gn_head_dynamics() {
    let dir = TestDir::new("omni-transfer-folo-v1");

    // 1. Build a real FoloModel("n", 80) with custom bn_eps != default and non-trivial BN stats;
    //    save both unfused & fused.
    let custom_eps = 1e-2f64;
    let mut v1_cfg = ModelConfig::new("n", 80).unwrap();
    v1_cfg.bn_eps = custom_eps;
    let v1_unfused = FoloModel::with_rng(v1_cfg, &mut Rng::seed(11)).unwrap();
    perturb_batchnorms_and_gamma(&v1_unfused, 12);
    let unfused_path = dir.path().join("folo_n_unfused.folo");
    v1_unfused.save(&unfused_path).unwrap();

    let v1_fused = v1_unfused.fused_eval_clone().unwrap();
    assert!(v1_fused.is_fused());
    let fused_path = dir.path().join("folo_n_fused.folo");
    v1_fused.save(&fused_path).unwrap();

    // Transfer both into identical TinyTest FoloOmniModels and compare!
    let omni_cfg = tiny_arena_model_cfg(2, 0);
    let omni_from_unfused = FoloOmniModel::new(omni_cfg.clone(), &mut Rng::seed(20)).unwrap();
    let omni_from_fused = FoloOmniModel::new(omni_cfg, &mut Rng::seed(20)).unwrap();
    let before = tensor_bits(&omni_from_unfused);

    let rep_unfused = transfer_from_world_or_vision(&omni_from_unfused, &unfused_path).unwrap();
    let rep_fused = transfer_from_world_or_vision(&omni_from_fused, &fused_path).unwrap();

    assert_eq!(rep_unfused.source_task, "detect");
    assert_eq!(rep_fused.source_task, "detect");
    assert_eq!(rep_unfused.loaded_names, rep_fused.loaded_names);
    assert_eq!(rep_unfused.skipped_names, rep_fused.skipped_names);
    assert_eq!(rep_unfused.loaded + rep_unfused.skipped_names.len(), omni_from_unfused.named_tensors().len());
    assert!(rep_unfused.loaded >= 10, "expected >= 10 transferred tensors, got {}", rep_unfused.loaded);
    assert!(
        rep_unfused.loaded_names.iter().any(|n| n == "encoder.stem_conv.conv.weight"),
        "stem conv must transfer from folo-n into TinyTest"
    );
    assert!(
        rep_unfused.loaded_names.iter().any(|n| n.starts_with("encoder.stage")),
        "backbone stage convs must transfer into encoder.stage*"
    );
    assert!(
        rep_unfused.loaded_names.iter().any(|n| n.starts_with("neck.")),
        "neck convs must transfer into neck.*"
    );

    // Verify exact mathematical BN folding with custom_eps on `encoder.stem_conv.conv.weight`.
    let raw_w = tensor_f32(&v1_unfused, "backbone.stem.conv.weight");
    let bn_g = tensor_f32(&v1_unfused, "backbone.stem.bn.weight");
    let bn_rv = tensor_f32(&v1_unfused, "backbone.stem.bn.running_var");
    let got_unfused = tensor_f32(&omni_from_unfused, "encoder.stem_conv.conv.weight");
    let got_fused = tensor_f32(&omni_from_fused, "encoder.stem_conv.conv.weight");
    let per_ch = raw_w.len() / bn_g.len();
    for (c, (&g, &rv)) in bn_g.iter().zip(&bn_rv).enumerate() {
        let k = g / (rv + custom_eps as f32).sqrt();
        for j in 0..per_ch {
            let idx = c * per_ch + j;
            let want = raw_w[idx] * k;
            assert!(
                (got_unfused[idx] - want).abs() < 1e-5,
                "unfused BN fold mismatch at [{c}, {j}]: got {}, want {want}",
                got_unfused[idx]
            );
            assert!(
                (got_fused[idx] - want).abs() < 1e-5,
                "fused conv mismatch at [{c}, {j}]: got {}, want {want}",
                got_fused[idx]
            );
        }
    }

    // Verify unfused vs fused transfer yields matching values on EVERY loaded tensor.
    for name in &rep_unfused.loaded_names {
        let a = tensor_f32(&omni_from_unfused, name);
        let b = tensor_f32(&omni_from_fused, name);
        assert_eq!(a.len(), b.len());
        for (i, (&x, &y)) in a.iter().zip(&b).enumerate() {
            assert!((x - y).abs() < 1e-5, "unfused vs fused mismatch at {name}[{i}]: {x} vs {y}");
        }
    }

    // Verify GroupNorm (gamma=1, beta=0), attention/RoPE, head, bridge, and dynamics stay untouched.
    let after = tensor_bits(&omni_from_unfused);
    for (name, before_v) in &before {
        if is_untouched_category(name) {
            assert!(
                !rep_unfused.loaded_names.contains(name),
                "category tensor `{name}` must never be overwritten by folo-vision transfer"
            );
            assert_eq!(&after[name], before_v, "untouched tensor `{name}` was mutated");
        }
    }
    assert_omni_forward_finite(&omni_from_unfused);
    assert_omni_forward_finite(&omni_from_fused);

    // 2. Also verify F16 exported FoloModel("n") -> FoloOmniModel(TinyTest) and FoloModel("n") -> Nano.
    let f16_path = dir.path().join("folo_n_f16.folo");
    v1_unfused.export(&f16_path, FloatDType::F16).unwrap();
    let omni_from_f16 = FoloOmniModel::new(tiny_arena_model_cfg(2, 0), &mut Rng::seed(20)).unwrap();
    let rep_f16 = transfer_from_world_or_vision(&omni_from_f16, &f16_path).unwrap();
    assert_eq!(rep_f16.loaded_names, rep_fused.loaded_names);
    let got_f16 = tensor_f32(&omni_from_f16, "encoder.stem_conv.conv.weight");
    for (i, (&x, &y)) in got_f16.iter().zip(&got_fused).enumerate() {
        assert!((x - y).abs() < 2e-2, "F16 vs F32 stem weight mismatch at {i}: {x} vs {y}");
    }
    assert_omni_forward_finite(&omni_from_f16);

    let nano_cfg =
        OmniModelConfig::new(OmniScale::Nano, [32, 32], 3, 2, WorldActionConfig::Discrete { num_actions: 4 });
    let omni_nano_from_n = FoloOmniModel::new(nano_cfg.clone(), &mut Rng::seed(21)).unwrap();
    let rep_n_into_nano = transfer_from_world_or_vision(&omni_nano_from_n, &unfused_path).unwrap();
    assert_eq!(rep_n_into_nano.source_task, "detect");
    assert!(rep_n_into_nano.loaded >= 6, "expected folo-n -> omni-n to transfer compatible convs");
    assert!(rep_n_into_nano.loaded_names.iter().any(|n| n == "neck.down4.conv.weight"));
    assert_omni_forward_finite(&omni_nano_from_n);

    // 3. Also verify real FoloModel("s", 80) -> FoloOmniModel(Nano) warm-start (folo-s-coco.folo workflow!).
    let v1_s = FoloModel::with_rng(ModelConfig::new("s", 80).unwrap(), &mut Rng::seed(15)).unwrap();
    perturb_batchnorms_and_gamma(&v1_s, 16);
    let s_path = dir.path().join("folo_s_coco.folo");
    v1_s.save(&s_path).unwrap();

    let omni_nano = FoloOmniModel::new(nano_cfg, &mut Rng::seed(21)).unwrap();
    let rep_s = transfer_from_world_or_vision(&omni_nano, &s_path).unwrap();
    assert_eq!(rep_s.source_task, "detect");
    assert!(rep_s.loaded_names.iter().any(|n| n == "encoder.stem_conv.conv.weight"));
    assert!(rep_s.loaded_names.iter().any(|n| n == "neck.down4.conv.weight"));
    assert!(
        rep_s.loaded >= 10,
        "expected >= 10 transferred tensors from folo-s into omni-n, got {}",
        rep_s.loaded
    );
    assert_omni_forward_finite(&omni_nano);
}

#[test]
fn transfer_from_folo_v1_checkpoint_prefers_ema_weights_and_bn() {
    let dir = TestDir::new("omni-transfer-folo-ema");

    let live = FoloModel::with_rng(ModelConfig::new("n", 4).unwrap(), &mut Rng::seed(30)).unwrap();
    perturb_batchnorms_and_gamma(&live, 31);
    let shadow = FoloModel::with_rng(ModelConfig::new("n", 4).unwrap(), &mut Rng::seed(30)).unwrap();
    let ema = ModelEma::new(shadow, &live).unwrap();
    // Overwrite EMA shadow tensors with distinct weights + BN stats so EMA != live.
    {
        let distinct = FoloModel::with_rng(ModelConfig::new("n", 4).unwrap(), &mut Rng::seed(99)).unwrap();
        perturb_batchnorms_and_gamma(&distinct, 100);
        let _ng = no_grad();
        for (dst, src) in ema.module().named_tensors().iter().zip(distinct.named_tensors()) {
            dst.tensor.copy_from(&src.tensor).unwrap();
        }
    }

    let groups = StandardGroups::from_module(&live).into_groups(1e-3, 0.9, 1e-4);
    let opt = AdamW::new(groups).unwrap();
    let sched = LrSchedule::new(DecayKind::Linear, 10, 1, 0.1, 1.0, 0.0, 0.9).unwrap();
    let rng_state = RngState { seed: 7, streams: BTreeMap::new() };
    let mut meta = live.metadata().unwrap();
    meta.kind = FileKind::Checkpoint;

    let ckpt_path = dir.path().join("folo_n_ckpt.folo");
    let train_cfg = serde_json::json!({"epochs": 10});
    save_checkpoint_any(
        &ckpt_path,
        &FileMetadata::Detect(meta),
        &CheckpointParts {
            model: &live,
            ema: Some(&ema),
            optimizer: &opt,
            schedule: &sched,
            rng: &rng_state,
            epoch: 3,
            best: BestState::default(),
            train_config: &train_cfg,
        },
    )
    .unwrap();

    let omni = FoloOmniModel::new(tiny_arena_model_cfg(2, 0), &mut Rng::seed(32)).unwrap();
    let rep = transfer_from_world_or_vision(&omni, &ckpt_path).unwrap();
    assert_eq!(rep.source_task, "detect");
    assert!(rep.loaded_names.iter().any(|n| n == "encoder.stem_conv.conv.weight"));

    // Must match EMA shadow folded weights, NOT live folded weights!
    let ema_fused = ema.module().fused_eval_clone().unwrap();
    let live_fused = live.fused_eval_clone().unwrap();
    let got = tensor_f32(&omni, "encoder.stem_conv.conv.weight");
    let want_ema = tensor_f32(&ema_fused, "backbone.stem.conv.weight");
    let want_live = tensor_f32(&live_fused, "backbone.stem.conv.weight");
    assert!(
        got.iter().zip(&want_ema).all(|(a, b)| (a - b).abs() < 1e-5),
        "checkpoint transfer must prefer ema.* weights and BN buffers"
    );
    assert!(
        got.iter().zip(&want_live).any(|(a, b)| (a - b).abs() > 1e-2),
        "EMA and live stem weights should differ in this test fixture"
    );
}

#[test]
fn transfer_from_folo_v2_unfused_and_fused_folds_wsqarep_and_bn() {
    let dir = TestDir::new("omni-transfer-folo-v2");

    // 1. Standard Conv3x3 stem + non-unit gamma_id + perturbed BN stats.
    let v2_cfg = FoloV2Config::new("n", 10).unwrap().with_spd_stem(false);
    let v2_unfused = FoloV2Model::with_rng(v2_cfg, &mut Rng::seed(40)).unwrap();
    perturb_batchnorms_and_gamma(&v2_unfused, 41);
    let unfused_path = dir.path().join("folo2_n_unfused.folo");
    v2_unfused.save(&unfused_path).unwrap();

    let v2_fused = v2_unfused.fused_eval_clone().unwrap();
    let fused_path = dir.path().join("folo2_n_fused.folo");
    v2_fused.save(&fused_path).unwrap();

    let nano_cfg =
        OmniModelConfig::new(OmniScale::Nano, [32, 32], 4, 2, WorldActionConfig::Discrete { num_actions: 4 });
    let omni_u = FoloOmniModel::new(nano_cfg.clone(), &mut Rng::seed(42)).unwrap();
    let omni_f = FoloOmniModel::new(nano_cfg.clone(), &mut Rng::seed(42)).unwrap();

    let rep_u = transfer_from_world_or_vision(&omni_u, &unfused_path).unwrap();
    let rep_f = transfer_from_world_or_vision(&omni_f, &fused_path).unwrap();
    assert_eq!(rep_u.source_task, "detect");
    assert_eq!(rep_u.loaded_names, rep_f.loaded_names);
    assert!(rep_u.loaded_names.iter().any(|n| n == "encoder.down5.conv.weight"));
    assert!(rep_u.loaded_names.iter().any(|n| n == "encoder.sppf.cv1.conv.weight"));
    assert!(rep_u.loaded_names.iter().any(|n| n == "encoder.sppf.cv2.conv.weight"));
    assert!(rep_u.loaded_names.iter().any(|n| n == "encoder.stage3.0.conv1.weight"));
    assert!(rep_u.loaded_names.iter().any(|n| n == "neck.down4.conv.weight"));

    for name in &rep_u.loaded_names {
        let a = tensor_f32(&omni_u, name);
        let b = tensor_f32(&omni_f, name);
        for (i, (&x, &y)) in a.iter().zip(&b).enumerate() {
            assert!((x - y).abs() < 1e-4, "v2 unfused vs fused mismatch at {name}[{i}]: {x} vs {y}");
        }
    }
    assert_omni_forward_finite(&omni_u);

    // 2. Default SPD stem (`spd_stem = true`): `[c0, 12, 1, 1]` stem must be skipped cleanly without
    //    overwriting `encoder.stem_conv` or contaminating other layers, while still transferring rest.
    let v2_spd = FoloV2Model::with_rng(FoloV2Config::new("n", 10).unwrap(), &mut Rng::seed(43)).unwrap();
    perturb_batchnorms_and_gamma(&v2_spd, 44);
    let spd_path = dir.path().join("folo2_n_spd.folo");
    v2_spd.save(&spd_path).unwrap();

    let omni_spd = FoloOmniModel::new(nano_cfg, &mut Rng::seed(45)).unwrap();
    let stem_before = tensor_f32(&omni_spd, "encoder.stem_conv.conv.weight");
    let rep_spd = transfer_from_world_or_vision(&omni_spd, &spd_path).unwrap();
    assert!(
        !rep_spd.loaded_names.iter().any(|n| n == "encoder.stem_conv.conv.weight"),
        "SPD 12-channel 1x1 stem must not match 3-channel 3x3 encoder.stem_conv"
    );
    assert_eq!(tensor_f32(&omni_spd, "encoder.stem_conv.conv.weight"), stem_before);
    assert!(rep_spd.loaded >= 6);
    assert_omni_forward_finite(&omni_spd);
}

#[test]
fn transfer_from_folo_vision_is_atomic_on_zero_match_corrupt_incomplete_and_broadcast_view() {
    let dir = TestDir::new("omni-transfer-vision-atomic");

    // 1. Zero-match fused detect file (no Conv2d shape matches any encoder/neck layer).
    struct DummyDetect {
        conv: Conv2d,
    }
    impl Module for DummyDetect {
        fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
            f("backbone.weird.conv", &self.conv);
        }
    }
    let dummy = DummyDetect {
        conv: Conv2d::new(Conv2dConfig::new(7, 7, 5).padding(2).bias(false), &mut Rng::seed(50)),
    };
    let mut meta =
        Metadata::new(FileKind::Weights, ModelConfig::new("n", 2).unwrap(), vec!["a".into(), "b".into()], 64)
            .unwrap();
    meta.fused = true;
    let zero_match_path = dir.path().join("zero_match_detect.folo");
    save_weights(&zero_match_path, &meta, &dummy).unwrap();

    let omni = FoloOmniModel::new(tiny_arena_model_cfg(2, 0), &mut Rng::seed(51)).unwrap();
    let before = tensor_bits(&omni);
    assert!(
        transfer_from_world_or_vision(&omni, &zero_match_path).is_err(),
        "zero-match detect file must return Err"
    );
    assert_eq!(tensor_bits(&omni), before, "zero-match transfer must not mutate model");

    // 2. Corrupt negative running_var in a matching layer must fail BEFORE mutating earlier layers!
    let bad_v1 = FoloModel::with_rng(ModelConfig::new("n", 4).unwrap(), &mut Rng::seed(52)).unwrap();
    {
        let _ng = no_grad();
        let bad_rv = bad_v1
            .named_tensors()
            .into_iter()
            .find(|nt| nt.name == "neck.down3.bn.running_var")
            .unwrap()
            .tensor;
        let neg = vec![-1.0f32; bad_rv.numel()];
        bad_rv.copy_from(&Tensor::from_vec(neg, bad_rv.dims()).unwrap()).unwrap();
    }
    let bad_path = dir.path().join("corrupt_bn_detect.folo");
    bad_v1.save(&bad_path).unwrap();
    assert!(
        transfer_from_world_or_vision(&omni, &bad_path).is_err(),
        "negative BN running_var must fail transfer"
    );
    assert_eq!(tensor_bits(&omni), before, "failed BN fold must leave all model tensors untouched");

    // 3. Non-finite bn.bias on a layer targeting a biasless ConvGnSilu (`backbone.stem -> encoder.stem_conv`)
    //    must still be rejected!
    let nan_bias_v1 = FoloModel::with_rng(ModelConfig::new("n", 4).unwrap(), &mut Rng::seed(53)).unwrap();
    {
        let _ng = no_grad();
        let bn_b = nan_bias_v1
            .named_tensors()
            .into_iter()
            .find(|nt| nt.name == "backbone.stem.bn.bias")
            .unwrap()
            .tensor;
        let mut vals = bn_b.to_vec::<f32>().unwrap();
        vals[0] = f32::NAN;
        bn_b.copy_from(&Tensor::from_vec(vals, bn_b.dims()).unwrap()).unwrap();
    }
    let nan_bias_path = dir.path().join("nan_bias_detect.folo");
    nan_bias_v1.save(&nan_bias_path).unwrap();
    assert!(
        transfer_from_world_or_vision(&omni, &nan_bias_path).is_err(),
        "NaN in bn.bias must be rejected even for biasless ConvGnSilu destinations"
    );
    assert_eq!(tensor_bits(&omni), before);

    // 4. Unfused v1 file (`fused = false`) with all 4 BN tensors stripped from `backbone.stem` must
    //    be rejected instead of silently loading the raw unfused kernel as fused.
    let v1_unfused = FoloModel::with_rng(ModelConfig::new("n", 4).unwrap(), &mut Rng::seed(54)).unwrap();
    let v1_meta = v1_unfused.metadata().unwrap();
    assert!(!v1_meta.fused);
    let missing_bn = FilteredTensors::from_module(&v1_unfused, |name| !name.starts_with("backbone.stem.bn."));
    let missing_bn_path = dir.path().join("unfused_missing_bn.folo");
    save_weights(&missing_bn_path, &v1_meta, &missing_bn).unwrap();
    let err = transfer_from_world_or_vision(&omni, &missing_bn_path).unwrap_err();
    assert!(
        err.to_string().contains("missing BatchNorm tensors"),
        "expected missing BatchNorm error, got: {err}"
    );
    assert_eq!(tensor_bits(&omni), before);

    // 5. Unfused v2 file (`fused = false`) with `gamma_id` stripped from an equal-channel
    //    `WsQARepConv3x3` block must be rejected instead of silently dropping the identity branch.
    let v2_unfused =
        FoloV2Model::with_rng(FoloV2Config::new("n", 4).unwrap().with_spd_stem(false), &mut Rng::seed(55))
            .unwrap();
    let v2_meta = v2_unfused.metadata().unwrap();
    assert!(!v2_meta.fused);
    let target_gamma = v2_unfused
        .named_tensors()
        .into_iter()
        .find(|nt| nt.name.starts_with("backbone.stage3.") && nt.name.ends_with(".gamma_id"))
        .expect("v2 stage3 must have equal-channel WsQARepConv3x3 gamma_id")
        .name;
    let missing_gamma = FilteredTensors::from_module(&v2_unfused, |name| name != target_gamma);
    let missing_gamma_path = dir.path().join("v2_missing_gamma_id.folo");
    save_weights(&missing_gamma_path, &v2_meta, &missing_gamma).unwrap();

    let nano_cfg =
        OmniModelConfig::new(OmniScale::Nano, [32, 32], 4, 2, WorldActionConfig::Discrete { num_actions: 4 });
    let mut omni_nano = FoloOmniModel::new(nano_cfg, &mut Rng::seed(56)).unwrap();
    let nano_before = tensor_bits(&omni_nano);
    let err_g = transfer_from_world_or_vision(&omni_nano, &missing_gamma_path).unwrap_err();
    assert!(err_g.to_string().contains("gamma_id"), "expected missing gamma_id error, got: {err_g}");
    assert_eq!(tensor_bits(&omni_nano), nano_before);

    // 5b. Fused v2 file (`fused = true`) with an orphaned unfused QARep branch (`*.w1x3` without
    //     `*.w3x3`) must be rejected rather than silently transferring other layers.
    let v2_fused = v2_unfused.fused_eval_clone().unwrap();
    let v2_fused_meta = v2_fused.metadata().unwrap();
    assert!(v2_fused_meta.fused);
    let mut orphan_entries: Vec<(String, Tensor, TensorKind)> =
        v2_fused.named_tensors().into_iter().map(|nt| (nt.name, nt.tensor, nt.kind)).collect();
    orphan_entries.push((
        "backbone.stage3.rep0.w1x3".to_string(),
        Tensor::zeros([16, 16, 1, 3]),
        TensorKind::Parameter,
    ));
    let orphan_mod = FilteredTensors { entries: orphan_entries };
    let orphan_path = dir.path().join("fused_with_orphan_w1x3.folo");
    save_weights(&orphan_path, &v2_fused_meta, &orphan_mod).unwrap();
    let err_orphan = transfer_from_world_or_vision(&omni_nano, &orphan_path).unwrap_err();
    assert!(
        err_orphan.to_string().contains("unfused tensor"),
        "expected orphaned unfused tensor error, got: {err_orphan}"
    );
    assert_eq!(tensor_bits(&omni_nano), nano_before);

    // 5c. Malformed `.w3x3` shapes (wrong rank-3 AND wrong rank-4 spatial dims) in an unfused v2
    //     file must both fail fast instead of silently dropping the block.
    for (tag, bad_shape) in [("rank3", vec![16usize, 16, 3]), ("spatial5x5", vec![16usize, 16, 5, 5])] {
        let target_w3x3 = v2_unfused
            .named_tensors()
            .into_iter()
            .find(|nt| nt.name.starts_with("backbone.stage3.") && nt.name.ends_with(".w3x3"))
            .expect("v2 stage3 w3x3")
            .name;
        let bad_entries: Vec<(String, Tensor, TensorKind)> = v2_unfused
            .named_tensors()
            .into_iter()
            .map(|nt| {
                if nt.name == target_w3x3 {
                    (nt.name, Tensor::zeros(bad_shape.as_slice()), nt.kind)
                } else {
                    (nt.name, nt.tensor, nt.kind)
                }
            })
            .collect();
        let bad_mod = FilteredTensors { entries: bad_entries };
        let bad_w3_path = dir.path().join(format!("v2_bad_w3x3_{tag}.folo"));
        save_weights(&bad_w3_path, &v2_meta, &bad_mod).unwrap();
        let err_w3 = transfer_from_world_or_vision(&omni_nano, &bad_w3_path).unwrap_err();
        assert!(
            err_w3.to_string().contains(".w3x3"),
            "expected malformed .w3x3 error for {tag}, got: {err_w3}"
        );
        assert_eq!(tensor_bits(&omni_nano), nano_before);
    }

    // 6. Late commit failure: replace `omni_nano.neck.down4.conv.weight` with a same-shape broadcast
    //    view; transfer must fail cleanly and leave earlier matched tensors untouched!
    let v1_s = FoloModel::with_rng(ModelConfig::new("s", 80).unwrap(), &mut Rng::seed(57)).unwrap();
    let v1_s_path = dir.path().join("folo_s_valid.folo");
    v1_s.save(&v1_s_path).unwrap();

    let down4_shape = omni_nano.neck.down4.conv.weight.shape().clone();
    let bcast_view = Tensor::ones([1, 1, 1, 1]).broadcast_to(&down4_shape).unwrap();
    omni_nano.neck.down4.conv.weight = bcast_view;
    let stem_before = tensor_bits(&omni_nano)["encoder.stem_conv.conv.weight"].clone();
    let down2_before = tensor_bits(&omni_nano)["encoder.down2.conv.weight"].clone();

    let err_bcast = transfer_from_world_or_vision(&omni_nano, &v1_s_path).unwrap_err();
    assert!(
        err_bcast.to_string().contains("broadcast/overlapping view"),
        "expected broadcast view error, got: {err_bcast}"
    );
    assert_eq!(
        tensor_bits(&omni_nano)["encoder.stem_conv.conv.weight"],
        stem_before,
        "earlier matched encoder.stem_conv must remain untouched on broadcast-view commit failure"
    );
    assert_eq!(
        tensor_bits(&omni_nano)["encoder.down2.conv.weight"],
        down2_before,
        "earlier matched encoder.down2 must remain untouched on broadcast-view commit failure"
    );
}

#[test]
fn transfer_low_coverage_warning_triggers_below_25_percent_and_stays_none_above() {
    let dir = TestDir::new("omni-transfer-low-cov");

    // 1. Loading a v1 BatchNorm `folo-n` detector into pure-GroupNorm `FoloOmniModel(Nano)`
    //    matches < 25% of tensors -> must populate `low_coverage_warning` explaining the mismatch.
    let v1_n = FoloModel::with_rng(ModelConfig::new("n", 80).unwrap(), &mut Rng::seed(61)).unwrap();
    let v1_n_path = dir.path().join("folo_n_coco.folo");
    v1_n.save(&v1_n_path).unwrap();

    let nano_cfg =
        OmniModelConfig::new(OmniScale::Nano, [32, 32], 3, 2, WorldActionConfig::Discrete { num_actions: 4 });
    let omni_nano = FoloOmniModel::new(nano_cfg.clone(), &mut Rng::seed(62)).unwrap();
    let rep_low = transfer_from_world_or_vision(&omni_nano, &v1_n_path).unwrap();
    assert!(rep_low.coverage() < 0.25, "expected < 25% coverage, got {:.3}", rep_low.coverage());
    let warn = rep_low
        .low_coverage_warning
        .as_deref()
        .expect("expected low_coverage_warning for < 25% detect warm-start");
    assert!(warn.contains("BatchNorm2d") && warn.contains("GroupNorm"), "unexpected warning: {warn}");

    // 2. Loading a full matching `omni` weights file matches 100% (>= 25%) -> `low_coverage_warning` is None.
    let omni_src = FoloOmniModel::new(nano_cfg.clone(), &mut Rng::seed(63)).unwrap();
    let omni_path = dir.path().join("omni_nano.folo");
    let omni_meta = folo_omni::OmniWeightsMeta::new(nano_cfg, folo_world::OdeSolver::Euler, 1, None).unwrap();
    folo_omni::save_omni_weights(&omni_path, &omni_src, &omni_meta, None).unwrap();
    let rep_high = transfer_from_world_or_vision(&omni_nano, &omni_path).unwrap();
    assert!(rep_high.coverage() >= 0.25, "expected >= 25% coverage, got {:.3}", rep_high.coverage());
    assert!(
        rep_high.low_coverage_warning.is_none(),
        "expected no low_coverage_warning on full omni transfer, got {:?}",
        rep_high.low_coverage_warning
    );
}
