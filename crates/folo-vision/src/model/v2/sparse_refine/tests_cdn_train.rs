use folo_core::rng::Rng;
use folo_data::AugmentConfig;
use folo_nn::Module;
use folo_test_support::TestDir;

use super::tests::{StopAfterEpoch, tiny_train_data, tiny_v2_train_cfg};
use super::{SPARSE_CDN_MAX_GROUPS, SPARSE_CDN_MAX_QUERIES};
use crate::model::HeadMode;
use crate::model::v2::{FoloV2Config, FoloV2Model};
use crate::test_util::f32v;
use crate::train::{
    AutoBatchRequest, OptimizerChoice, ResumeOverrides, TrainConfig, TrainOptions, Trainer,
    estimate_training_footprint,
};

#[test]
fn cdn_and_aux_config_validation_and_json() {
    // Default-disabled JSON omission and backward compatibility.
    let base_tc = TrainConfig::for_arch("folo2-n");
    let json = serde_json::to_string(&base_tc).unwrap();
    assert!(
        !json.contains("sparse_aux_gain")
            && !json.contains("sparse_cdn_gain")
            && !json.contains("sparse_cdn_groups")
    );
    assert_eq!(serde_json::from_str::<TrainConfig>(&json).unwrap(), base_tc);

    // Validation rejects negative, non-finite, >10, v1, k=0, aux with layers<=1, and invalid groups.
    for bad in [-0.1, f32::NAN, f32::INFINITY, 10.1] {
        let mut tc = TrainConfig::for_arch("folo2-n");
        tc.v2_sparse_refine_k = Some(32);
        tc.v2_sparse_refine_layers = Some(2);
        tc.sparse_cdn_gain = bad;
        assert!(tc.validate().is_err(), "cdn={bad} should fail");
        tc.sparse_cdn_gain = 0.0;
        tc.sparse_aux_gain = bad;
        assert!(tc.validate().is_err(), "aux={bad} should fail");
    }
    for bad_l in [None, Some(0), Some(1)] {
        let mut tc = TrainConfig::for_arch("folo2-n");
        tc.v2_sparse_refine_k = Some(32);
        tc.v2_sparse_refine_layers = bad_l;
        tc.sparse_aux_gain = 0.5;
        assert!(tc.validate().is_err(), "aux with layers={bad_l:?} should fail");
    }
    let mut bad_g = TrainConfig::for_arch("folo2-n");
    bad_g.sparse_cdn_groups = 0;
    assert!(bad_g.validate().is_err());
    bad_g.sparse_cdn_groups = SPARSE_CDN_MAX_GROUPS + 1;
    assert!(bad_g.validate().is_err());
    let mut v1 = TrainConfig::for_arch("folo-n");
    v1.sparse_cdn_gain = 0.5;
    assert!(v1.validate().is_err());
    let mut v1_g = TrainConfig::for_arch("folo-n");
    v1_g.sparse_cdn_groups = 3;
    assert!(v1_g.validate().is_err(), "non-default sparse_cdn_groups on v1 should fail");
    let mut no_k = TrainConfig::for_arch("folo2-n");
    no_k.sparse_cdn_gain = 0.5;
    assert!(no_k.validate().is_err());
    no_k.v2_sparse_refine_k = Some(0);
    assert!(no_k.validate().is_err());
}

#[test]
fn cdn_and_aux_auto_batch_footprint() {
    // Standalone from_train_config resolves v2 overrides, adds zero model_params/fixed_bytes,
    // increases per_sample_bytes, and tracks high-nc single-tensor peak memory.
    let v2_mc = FoloV2Config::new("n", 80)
        .unwrap()
        .with_iou_head(true)
        .with_sparse_refine_k(300)
        .with_sparse_refine_layers(2)
        .to_model_config()
        .unwrap();
    let fp_of = |aux: bool, cdn: bool| {
        let mut tc = TrainConfig::for_arch("folo2-n");
        tc.v2_iou_head = Some(true);
        tc.v2_sparse_refine_k = Some(300);
        tc.v2_sparse_refine_layers = Some(2);
        tc.sparse_aux_gain = if aux { 0.5 } else { 0.0 };
        tc.sparse_cdn_gain = if cdn { 0.5 } else { 0.0 };
        let req_standalone = AutoBatchRequest::from_train_config(&tc, 80, 100, None, None, None).unwrap();
        let fp_s = estimate_training_footprint(&req_standalone).unwrap();
        let fp_m = estimate_training_footprint(&req_standalone.with_model_config(v2_mc.clone())).unwrap();
        assert_eq!(fp_s, fp_m, "standalone from_train_config must match explicit ModelConfig");
        fp_s
    };
    let fp_base = fp_of(false, false);
    let fp_aux = fp_of(true, false);
    let fp_cdn = fp_of(false, true);
    let fp_both = fp_of(true, true);
    assert_eq!(fp_base.model_params, fp_both.model_params);
    assert_eq!(fp_base.fixed_bytes, fp_both.fixed_bytes);
    assert!(fp_aux.per_sample_bytes > fp_base.per_sample_bytes);
    assert!(fp_cdn.per_sample_bytes > fp_base.per_sample_bytes);
    assert!(fp_both.per_sample_bytes > fp_aux.per_sample_bytes);

    // Small image + high nc: CDN [B, N_dn, nc] tensor exceeds dense [B, nc, A] peak.
    let mut tc_hi = TrainConfig::for_arch("folo2-n");
    tc_hi.imgsz = 64;
    tc_hi.v2_sparse_refine_k = Some(32);
    tc_hi.v2_sparse_refine_layers = Some(2);
    let fp_hi_base = estimate_training_footprint(
        &AutoBatchRequest::from_train_config(&tc_hi, 5000, 10, None, None, None).unwrap(),
    )
    .unwrap();
    tc_hi.sparse_cdn_gain = 0.5;
    let fp_hi_cdn = estimate_training_footprint(
        &AutoBatchRequest::from_train_config(&tc_hi, 5000, 10, None, None, None).unwrap(),
    )
    .unwrap();
    let min_cdn_cls = 4 * (SPARSE_CDN_MAX_QUERIES as u64) * 5000;
    assert!(
        fp_hi_cdn.max_single_tensor_per_sample >= min_cdn_cls
            && fp_hi_cdn.max_single_tensor_per_sample > fp_hi_base.max_single_tensor_per_sample
    );
}

#[test]
fn cdn_and_aux_transfer_checkpoint_validation() {
    // Transfer checkpoint inheritance: k=32, layers=2 allows CDN+aux without re-specifying k/layers;
    // k=0 rejects both; k=32, layers=1 rejects sparse_aux_gain while allowing sparse_cdn_gain.
    let tmp = TestDir::new("folo-sparse-cdn-transfer");
    let data = tiny_train_data(2, 1, 71);
    let save_ckpt = |name: &str, cfg: FoloV2Config, seed: u64| {
        let mut m = FoloV2Model::with_rng(cfg, &mut Rng::seed(seed)).unwrap();
        m.set_classes(vec!["circle".into(), "square".into()]).unwrap();
        let path = tmp.join(name);
        m.save(&path).unwrap();
        path
    };
    let two_l_path = save_ckpt(
        "two_layers.folo",
        FoloV2Config::new("n", 2).unwrap().with_sparse_refine_k(32).with_sparse_refine_layers(2),
        4,
    );
    let plain_path = save_ckpt("plain.folo", FoloV2Config::new("n", 2).unwrap(), 5);
    let one_l_path = save_ckpt(
        "one_layer.folo",
        FoloV2Config::new("n", 2).unwrap().with_sparse_refine_k(32).with_sparse_refine_layers(1),
        6,
    );

    let mut inherit_cfg = tiny_v2_train_cfg();
    inherit_cfg.sparse_cdn_gain = 0.5;
    inherit_cfg.sparse_aux_gain = 0.25;

    for (dir, ckpt, aux, want_ok, msg) in [
        ("inh_ok", two_l_path, 0.25, true, "k=32, layers=2 should inherit for CDN+aux"),
        ("inh_rej", plain_path, 0.25, false, "k=0 must reject sparse_cdn_gain/sparse_aux_gain"),
        ("inh_l1_aux_rej", one_l_path.clone(), 0.25, false, "layers=1 must reject sparse_aux_gain"),
        ("inh_l1_cdn_ok", one_l_path, 0.0, true, "layers=1 should allow sparse_cdn_gain alone"),
    ] {
        let mut cfg = inherit_cfg.clone();
        cfg.sparse_aux_gain = aux;
        let opts = TrainOptions { run_dir: Some(tmp.join(dir)), weights: Some(ckpt), ..Default::default() };
        assert_eq!(Trainer::new(cfg, data.clone(), opts).is_ok(), want_ok, "{msg}");
    }
}

#[test]
fn cdn_and_aux_trainer_bit_exact_resume() {
    // 2-epoch Trainer + --resume bit-exactness with sparse_aux_gain + sparse_cdn_gain + dfl_margin + o2o + close_mosaic.
    let tmp = TestDir::new("folo-sparse-cdn-resume");
    let data = tiny_train_data(1, 1, 71);
    let make_cfg = |epochs: u32| {
        let mut cfg = tiny_v2_train_cfg();
        (cfg.batch, cfg.nbs, cfg.epochs, cfg.seed, cfg.optimizer, cfg.head) =
            (1, 1, epochs, 23, OptimizerChoice::Sgd, HeadMode::O2o);
        cfg.dfl_margin = Some(2);
        cfg.v2_iou_head = Some(true);
        cfg.v2_sparse_refine_k = Some(16);
        cfg.v2_sparse_refine_layers = Some(2);
        (cfg.sparse_aux_gain, cfg.sparse_cdn_gain, cfg.sparse_cdn_groups) = (0.4, 0.6, 2);
        cfg.augment = AugmentConfig { mosaic: 1.0, close_mosaic: 1, ..AugmentConfig::none() };
        cfg
    };

    // Uninterrupted 2-epoch run.
    let dir_full = tmp.join("full");
    let mut t_full = Trainer::new(
        make_cfg(2),
        data.clone(),
        TrainOptions { run_dir: Some(dir_full.clone()), ..TrainOptions::default() },
    )
    .unwrap();
    let rep_full = t_full.run().unwrap();
    assert_eq!(rep_full.epochs_completed, 2);

    // Split run: stop after epoch 1, then resume through epoch 2.
    let dir_split = tmp.join("split");
    let mut t_part1 = Trainer::new(
        make_cfg(2),
        data.clone(),
        TrainOptions {
            run_dir: Some(dir_split.clone()),
            after_epoch: Some(Box::new(StopAfterEpoch(1))),
            ..TrainOptions::default()
        },
    )
    .unwrap();
    let rep1 = t_part1.run().unwrap();
    assert_eq!(rep1.epochs_completed, 1);

    let mut t_part2 = Trainer::resume(
        dir_split.join("weights/last.folo"),
        data,
        TrainOptions { run_dir: Some(dir_split.clone()), ..TrainOptions::default() },
        ResumeOverrides::default(),
    )
    .unwrap();
    let rep2 = t_part2.run().unwrap();
    assert_eq!(rep2.epochs_completed, 2);

    // Weights and epoch-2 train loss must match bit-for-bit.
    assert_eq!(rep_full.epochs[1].train_loss, rep2.epochs[0].train_loss);
    let m_full = FoloV2Model::open(dir_full.join("weights/last.folo")).unwrap();
    let m_split = FoloV2Model::open(dir_split.join("weights/last.folo")).unwrap();
    for (a, b) in m_full.named_tensors().iter().zip(m_split.named_tensors()) {
        assert_eq!(a.name, b.name);
        assert_eq!(f32v(&a.tensor), f32v(&b.tensor), "resume mismatch on {}", a.name);
    }
}
