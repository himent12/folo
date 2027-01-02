use folo_data::AugmentConfig;
use folo_nn::Module;
use folo_test_support::TestDir;

use super::tests::{StopAfterEpoch, save_v2, sparse_v2_cfg, tiny_train_data, tiny_v2_train_cfg};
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
    let v2_sp =
        TrainConfig { v2_sparse_refine_k: Some(32), v2_sparse_refine_layers: Some(2), ..base_tc.clone() };
    for bad in [-0.1, f32::NAN, f32::INFINITY, 10.1] {
        assert!(TrainConfig { sparse_cdn_gain: bad, ..v2_sp.clone() }.validate().is_err(), "cdn={bad}");
        assert!(TrainConfig { sparse_aux_gain: bad, ..v2_sp.clone() }.validate().is_err(), "aux={bad}");
    }
    for bad_l in [None, Some(0), Some(1)] {
        assert!(
            TrainConfig { v2_sparse_refine_layers: bad_l, sparse_aux_gain: 0.5, ..v2_sp.clone() }
                .validate()
                .is_err()
        );
    }
    for tc in [
        TrainConfig { sparse_cdn_groups: 0, ..base_tc.clone() },
        TrainConfig { sparse_cdn_groups: SPARSE_CDN_MAX_GROUPS + 1, ..base_tc.clone() },
        TrainConfig { sparse_cdn_gain: 0.5, ..TrainConfig::for_arch("folo-n") },
        TrainConfig { sparse_cdn_groups: 3, ..TrainConfig::for_arch("folo-n") },
        TrainConfig { sparse_cdn_gain: 0.5, ..base_tc.clone() },
        TrainConfig { sparse_cdn_gain: 0.5, v2_sparse_refine_k: Some(0), ..base_tc },
    ] {
        assert!(tc.validate().is_err());
    }
}

#[test]
fn cdn_and_aux_auto_batch_footprint() {
    // Standalone from_train_config resolves v2 overrides, adds zero model_params/fixed_bytes,
    // increases per_sample_bytes, and tracks high-nc single-tensor peak memory.
    let v2_mc = sparse_v2_cfg("n", 80, 300, 2).with_iou_head(true).to_model_config().unwrap();
    let fp_of = |aux: bool, cdn: bool| {
        let tc = TrainConfig {
            v2_iou_head: Some(true),
            v2_sparse_refine_k: Some(300),
            v2_sparse_refine_layers: Some(2),
            sparse_aux_gain: if aux { 0.5 } else { 0.0 },
            sparse_cdn_gain: if cdn { 0.5 } else { 0.0 },
            ..TrainConfig::for_arch("folo2-n")
        };
        let req = AutoBatchRequest::from_train_config(&tc, 80, 100, None, None, None).unwrap();
        let fp_s = estimate_training_footprint(&req).unwrap();
        assert_eq!(fp_s, estimate_training_footprint(&req.with_model_config(v2_mc.clone())).unwrap());
        fp_s
    };
    let (fp_base, fp_aux, fp_cdn, fp_both) =
        (fp_of(false, false), fp_of(true, false), fp_of(false, true), fp_of(true, true));
    assert_eq!((fp_base.model_params, fp_base.fixed_bytes), (fp_both.model_params, fp_both.fixed_bytes));
    assert!(
        fp_aux.per_sample_bytes > fp_base.per_sample_bytes
            && fp_cdn.per_sample_bytes > fp_base.per_sample_bytes
            && fp_both.per_sample_bytes > fp_aux.per_sample_bytes
    );

    // Small image + high nc: CDN [B, N_dn, nc] tensor exceeds dense [B, nc, A] peak.
    let fp_hi = |cdn_gain| {
        let tc = TrainConfig {
            imgsz: 64,
            v2_sparse_refine_k: Some(32),
            v2_sparse_refine_layers: Some(2),
            sparse_cdn_gain: cdn_gain,
            ..TrainConfig::for_arch("folo2-n")
        };
        estimate_training_footprint(
            &AutoBatchRequest::from_train_config(&tc, 5000, 10, None, None, None).unwrap(),
        )
        .unwrap()
    };
    let (fp_hi_base, fp_hi_cdn) = (fp_hi(0.0), fp_hi(0.5));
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
    let (data, cls) = (tiny_train_data(2, 1, 71), &["circle", "square"]);
    let two_l_path = save_v2(&tmp, "two_layers.folo", sparse_v2_cfg("n", 2, 32, 2), cls, 4);
    let plain_path = save_v2(&tmp, "plain.folo", FoloV2Config::new("n", 2).unwrap(), cls, 5);
    let one_l_path = save_v2(&tmp, "one_layer.folo", sparse_v2_cfg("n", 2, 32, 1), cls, 6);

    for (dir, ckpt, aux, want_ok, msg) in [
        ("inh_ok", two_l_path, 0.25, true, "k=32, layers=2 should inherit for CDN+aux"),
        ("inh_rej", plain_path, 0.25, false, "k=0 must reject sparse_cdn_gain/sparse_aux_gain"),
        ("inh_l1_aux_rej", one_l_path.clone(), 0.25, false, "layers=1 must reject sparse_aux_gain"),
        ("inh_l1_cdn_ok", one_l_path, 0.0, true, "layers=1 should allow sparse_cdn_gain alone"),
    ] {
        let cfg = TrainConfig { sparse_cdn_gain: 0.5, sparse_aux_gain: aux, ..tiny_v2_train_cfg() };
        let opts = TrainOptions { run_dir: Some(tmp.join(dir)), weights: Some(ckpt), ..Default::default() };
        assert_eq!(Trainer::new(cfg, data.clone(), opts).is_ok(), want_ok, "{msg}");
    }
}

#[test]
fn cdn_and_aux_trainer_bit_exact_resume() {
    // 2-epoch Trainer + --resume bit-exactness with sparse_aux_gain + sparse_cdn_gain + dfl_margin + o2o + close_mosaic.
    let tmp = TestDir::new("folo-sparse-cdn-resume");
    let data = tiny_train_data(1, 1, 71);
    let cfg = TrainConfig {
        batch: 1,
        nbs: 1,
        epochs: 2,
        seed: 23,
        optimizer: OptimizerChoice::Sgd,
        head: HeadMode::O2o,
        dfl_margin: Some(2),
        v2_iou_head: Some(true),
        v2_sparse_refine_k: Some(16),
        v2_sparse_refine_layers: Some(2),
        sparse_aux_gain: 0.4,
        sparse_cdn_gain: 0.6,
        sparse_cdn_groups: 2,
        augment: AugmentConfig { mosaic: 1.0, close_mosaic: 1, ..AugmentConfig::none() },
        ..tiny_v2_train_cfg()
    };

    let (dir_full, dir_split) = (tmp.join("full"), tmp.join("split"));
    let opts_in = |dir: &std::path::Path, stop: Option<u32>| TrainOptions {
        run_dir: Some(dir.to_path_buf()),
        after_epoch: stop.map(|e| Box::new(StopAfterEpoch(e)) as Box<dyn crate::train::EpochHook>),
        ..Default::default()
    };
    let rep_full = Trainer::new(cfg.clone(), data.clone(), opts_in(&dir_full, None)).unwrap().run().unwrap();
    assert_eq!(rep_full.epochs_completed, 2);
    assert_eq!(
        Trainer::new(cfg, data.clone(), opts_in(&dir_split, Some(1)))
            .unwrap()
            .run()
            .unwrap()
            .epochs_completed,
        1
    );
    let rep2 = Trainer::resume(
        dir_split.join("weights/last.folo"),
        data,
        opts_in(&dir_split, None),
        ResumeOverrides::default(),
    )
    .unwrap()
    .run()
    .unwrap();
    assert_eq!(rep2.epochs_completed, 2);

    // Weights and epoch-2 train loss must match bit-for-bit.
    assert_eq!(rep_full.epochs[1].train_loss, rep2.epochs[0].train_loss);
    let m_full = FoloV2Model::open(dir_full.join("weights/last.folo")).unwrap();
    let m_split = FoloV2Model::open(dir_split.join("weights/last.folo")).unwrap();
    for (a, b) in m_full.named_tensors().iter().zip(m_split.named_tensors()) {
        assert_eq!((&a.name, f32v(&a.tensor)), (&b.name, f32v(&b.tensor)), "resume mismatch on {}", a.name);
    }
}
