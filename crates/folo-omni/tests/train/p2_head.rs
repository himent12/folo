//! Training & warm-start transfer integration tests for opt-in stride-4 `P2` head (`p2_head = true`):
//! 1. `--transfer-from` from a `p2_head = false` omni checkpoint loads ALL `p3..p5` + encoder +
//!    dynamics + bridge tensors and skips ONLY `neck.out2_*` and `detect_head.*.p2.*`.
//! 2. `--transfer-from` from a `folo-vision` v2 (`FoloV2Model`, `[8, 16, 32]`) checkpoint into a
//!    `p2_head = true` Nano model transfers `p3..p5` head weights and leaves `neck.out2_*` and
//!    `detect_head.*.p2.*` untouched.
//! 3. Short Joint & VisionOnly training with `p2_head = true` (`subcell_weight > 0`,
//!    `feature_style_jitter_prob > 0`, `o2o_head = true`) verifies finite loss, non-zero P2 grads,
//!    and checkpoint save/resume roundtrip.

use std::collections::HashMap;

use folo_core::Tensor;
use folo_core::rng::Rng;
use folo_nn::Module;
use folo_test_support::TestDir;
use folo_vision::model::v2::{FoloV2Config, FoloV2Model};
use folo_world::{OdeSolver, WorldActionConfig};

use folo_omni::{
    FoloOmniModel, OmniDiagnoseConfig, OmniModelConfig, OmniObjective, OmniObjectiveConfig, OmniScale,
    OmniTrainer, OmniWeightsMeta, diagnose_omni_vision_dataset, inspect_omni_checkpoint, save_omni_weights,
    transfer_from_world_or_vision,
};

use super::{
    assert_grad_nonzero, joint_cfg, make_arena_world_ds, make_tiny_vision_ds, new_vision_tr, new_world_tr,
    tiny_arena_model_cfg, vision_cfg,
};

fn tensor_bits_map(m: &FoloOmniModel) -> HashMap<String, Vec<u32>> {
    m.named_tensors()
        .into_iter()
        .map(|nt| (nt.name, nt.tensor.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect()))
        .collect()
}

fn is_p2_only_tensor(name: &str) -> bool {
    name.starts_with("neck.out2_proj.")
        || name.starts_with("neck.out2_res.")
        || name.starts_with("detect_head.box.p2.")
        || name.starts_with("detect_head.cls.p2.")
        || name.starts_with("detect_head.o2o.p2.")
}

#[test]
fn p2_head_transfer_from_omni_and_vision_v2() {
    let dir = TestDir::new("omni-p2-transfer");

    // 1. Transfer from a `p2_head = false` omni checkpoint into a `p2_head = true` omni model:
    //    EVERY non-P2 tensor (`encoder`, `neck.{td4..out5}`, `detect_head.*.{p3..p5}`, `dynamics`,
    //    `object_prior`, `future_adapter`, `predictive_gate`) must load; ONLY P2 tensors skip.
    let src_cfg = tiny_arena_model_cfg(2, 8).with_o2o_head(true).with_iou_head(true);
    let src_model = FoloOmniModel::new(src_cfg.clone(), &mut Rng::seed(4101)).unwrap();
    let src_path = dir.path().join("omni_no_p2.folo");
    save_omni_weights(
        &src_path,
        &src_model,
        &OmniWeightsMeta::new(src_cfg.clone(), OdeSolver::Euler, 1, None).unwrap(),
        None,
    )
    .unwrap();

    let dst_cfg = src_cfg.with_p2_head(true);
    let dst_model = FoloOmniModel::new(dst_cfg, &mut Rng::seed(4102)).unwrap();
    let dst_before = tensor_bits_map(&dst_model);
    let src_bits = tensor_bits_map(&src_model);

    let rep = transfer_from_world_or_vision(&dst_model, &src_path).unwrap();
    assert_eq!(rep.source_task, "omni");
    assert_eq!(rep.loaded, src_bits.len(), "every tensor from p2_head=false checkpoint must load");
    assert!(!rep.skipped_names.is_empty());
    assert!(
        rep.skipped_names.iter().all(|n| is_p2_only_tensor(n)),
        "only P2 tensors may be skipped, got: {:?}",
        rep.skipped_names
    );
    let dst_after = tensor_bits_map(&dst_model);
    for (name, bits) in &src_bits {
        assert_eq!(dst_after.get(name).unwrap(), bits, "transferred `{name}` must match source bit-exact");
    }
    for name in &rep.skipped_names {
        assert_eq!(dst_after[name], dst_before[name], "skipped P2 `{name}` must stay untouched");
    }

    // 1b. Reverse transfer (`p2_head = true` -> `p2_head = false`): every tensor on the `p2_head = false`
    //     destination must load bit-exact with zero skipped destination tensors.
    let p2_src_path = dir.path().join("omni_with_p2.folo");
    save_omni_weights(
        &p2_src_path,
        &dst_model,
        &OmniWeightsMeta::new(dst_model.config().clone(), OdeSolver::Euler, 1, None).unwrap(),
        None,
    )
    .unwrap();
    let rev_dst = FoloOmniModel::new(src_model.config().clone(), &mut Rng::seed(4103)).unwrap();
    let rev_rep = transfer_from_world_or_vision(&rev_dst, &p2_src_path).unwrap();
    assert_eq!(rev_rep.source_task, "omni");
    assert_eq!(rev_rep.loaded, src_bits.len());
    assert!(rev_rep.skipped_names.is_empty(), "reverse transfer skipped: {:?}", rev_rep.skipped_names);
    let rev_after = tensor_bits_map(&rev_dst);
    for (name, bits) in &rev_after {
        assert_eq!(dst_after.get(name).unwrap(), bits, "reverse transferred `{name}` mismatch");
    }

    // 2. Transfer from a `folo-vision` v2 (`FoloV2Model`, `[8, 16, 32]`) checkpoint into a
    //    `p2_head = true` Nano model transfers `detect_head.{box,cls}.{p3..p5}.*` and leaves
    //    `neck.out2_*` and `detect_head.*.p2.*` completely untouched.
    let v2 =
        FoloV2Model::with_rng(FoloV2Config::new("n", 4).unwrap().with_spd_stem(false), &mut Rng::seed(4110))
            .unwrap();
    let v2_path = dir.path().join("folo_v2_n.folo");
    v2.save(&v2_path).unwrap();

    let nano_p2_cfg =
        OmniModelConfig::new(OmniScale::Nano, [32, 32], 4, 2, WorldActionConfig::Discrete { num_actions: 4 })
            .with_p2_head(true);
    let nano_p2 = FoloOmniModel::new(nano_p2_cfg, &mut Rng::seed(4111)).unwrap();
    let nano_before = tensor_bits_map(&nano_p2);
    let v2_rep = transfer_from_world_or_vision(&nano_p2, &v2_path).unwrap();
    assert_eq!(v2_rep.source_task, "detect");
    assert!(
        v2_rep.loaded_names.iter().any(|n| n.starts_with("detect_head.box.p3.")),
        "expected p3 box head transfer from v2 into p2_head=true Nano: {:?}",
        v2_rep.loaded_names
    );
    assert!(
        v2_rep.loaded_names.iter().any(|n| n.starts_with("detect_head.cls.p5.")),
        "expected p5 cls head transfer from v2 into p2_head=true Nano"
    );
    assert!(
        !v2_rep.loaded_names.iter().any(|n| is_p2_only_tensor(n)),
        "v2 transfer must never write into P2-only tensors"
    );
    let nano_after = tensor_bits_map(&nano_p2);
    for (name, before) in &nano_before {
        if is_p2_only_tensor(name) {
            assert_eq!(&nano_after[name], before, "P2 tensor `{name}` must stay untouched after v2 transfer");
        }
    }

    // 1c. `omni(p2_head = true, dfl_margin = 0)` -> `omni(p2_head = true, dfl_margin = 2)`:
    //     MUST skip all 16 `detect_head.box.{p2,p3,p4,p5}.{out,iou_out}.{weight,bias}` tensors
    //     while loading `neck.out2_*`, `detect_head.cls.p2.*`, `detect_head.box.p2.conv*`, and all
    //     other tensors bit-exact.
    let p2_m2_cfg = dst_model.config().clone().with_dfl_margin(2);
    let p2_m2 = FoloOmniModel::new(p2_m2_cfg, &mut Rng::seed(4104)).unwrap();
    let p2_m2_before = tensor_bits_map(&p2_m2);
    let m2_rep = transfer_from_world_or_vision(&p2_m2, &p2_src_path).unwrap();
    assert_eq!(m2_rep.source_task, "omni");
    assert_eq!(
        m2_rep.skipped_names.len(),
        16,
        "p2_head=true dfl_margin 0->2 must skip 16 box/iou output tensors across p2..p5, got: {:?}",
        m2_rep.skipped_names
    );
    for level in ["p2", "p3", "p4", "p5"] {
        for slot in ["out", "iou_out"] {
            for param in ["weight", "bias"] {
                let want = format!("detect_head.box.{level}.{slot}.{param}");
                assert!(
                    m2_rep.skipped_names.contains(&want),
                    "expected `{want}` to be skipped on dfl_margin mismatch"
                );
            }
        }
    }
    let p2_m2_after = tensor_bits_map(&p2_m2);
    for name in &m2_rep.skipped_names {
        assert_eq!(p2_m2_after[name], p2_m2_before[name], "skipped `{name}` must keep fresh prior");
    }
    for name in [
        "neck.out2_proj.conv.weight",
        "detect_head.cls.p2.out.weight",
        "detect_head.box.p2.conv0.conv.weight",
    ] {
        assert_eq!(
            p2_m2_after.get(name).unwrap(),
            dst_after.get(name).unwrap(),
            "non-box-out P2 tensor `{name}` must transfer bit-exact across dfl_margin change"
        );
    }

    // 2b. `folo-vision` v2 (`dfl_margin = 0`) -> `omni(p2_head = true, dfl_margin = 2)`:
    //     skips `detect_head.box.{p3..p5}.{out,iou_out}.*` AND keeps all P2 tensors untouched.
    let nano_p2_m2 =
        FoloOmniModel::new(nano_p2.config().clone().with_dfl_margin(2), &mut Rng::seed(4112)).unwrap();
    let nano_p2_m2_before = tensor_bits_map(&nano_p2_m2);
    let v2_m2_rep = transfer_from_world_or_vision(&nano_p2_m2, &v2_path).unwrap();
    assert_eq!(v2_m2_rep.source_task, "detect");
    assert!(
        v2_m2_rep.loaded_names.iter().any(|n| n.starts_with("detect_head.box.p3.conv")),
        "expected p3 box conv transfer from v2"
    );
    assert!(
        !v2_m2_rep.loaded_names.iter().any(|n| {
            n.starts_with("detect_head.box.") && (n.contains(".out.") || n.contains(".iou_out."))
        }),
        "v2 dfl_margin=0 must not overwrite box.*.{{out,iou_out}} on dfl_margin=2 omni"
    );
    let nano_p2_m2_after = tensor_bits_map(&nano_p2_m2);
    for (name, before) in &nano_p2_m2_before {
        if is_p2_only_tensor(name) {
            assert_eq!(&nano_p2_m2_after[name], before, "P2 tensor `{name}` must stay untouched");
        }
    }
}

#[test]
fn p2_head_training_grads_joint_vision_only_and_resume() {
    let dir = TestDir::new("omni-p2-train");

    // 1. Direct `OmniObjective::compute_vision_only_step_with_rng` with `subcell_weight > 0`,
    //    `feature_style_jitter_prob = 1.0`, and `o2o_head = true` produces finite loss and
    //    non-zero grads on `out2_*` and `detect_head.{box,cls,o2o}.p2.*`.
    let mcfg = tiny_arena_model_cfg(2, 8).with_p2_head(true).with_o2o_head(true);
    let model = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(4201)).unwrap();
    let ds = make_arena_world_ds(&dir, 3, 6, true, 4202);
    let ocfg = OmniObjectiveConfig {
        subcell_weight: 0.5,
        feature_style_jitter_prob: 1.0,
        ..OmniObjectiveConfig::default()
    };
    let obj = OmniObjective::new(ocfg).unwrap();
    let mut rng = Rng::seed(4203);
    let x = Tensor::randn([2, 3, 32, 32], 0.0, 0.4, &mut rng);
    // [batch_idx, class_id, cx_norm, cy_norm, w_norm, h_norm] — includes a tiny (< 4 px) box for subcell.
    let targets: [[f32; 6]; 3] = [
        [0.0, 0.0, 0.35, 0.35, 0.25, 0.25],
        [0.0, 1.0, 0.70, 0.70, 0.08, 0.08],
        [1.0, 2.0, 0.40, 0.40, 0.25, 0.25],
    ];
    let loss_out = obj.compute_vision_only_step_with_rng(&model, &x, &targets, 0.5, Some(&mut rng)).unwrap();
    assert!(loss_out.total.item::<f32>().unwrap().is_finite());
    let grads = loss_out.total.backward().unwrap();
    assert_grad_nonzero(&grads, &model.neck.out2_proj.as_ref().unwrap().conv.weight, 1e-7, "neck.out2_proj");
    assert_grad_nonzero(
        &grads,
        &model.neck.out2_res.as_ref().unwrap().conv1.weight,
        1e-7,
        "neck.out2_res.conv1",
    );
    assert_grad_nonzero(
        &grads,
        &model.detect_head.p2_level.as_ref().unwrap().box_branch.out.weight,
        1e-7,
        "detect_head.box.p2.out",
    );
    assert_grad_nonzero(
        &grads,
        &model.detect_head.p2_level.as_ref().unwrap().cls_branch.out.weight,
        1e-7,
        "detect_head.cls.p2.out",
    );
    assert_grad_nonzero(
        &grads,
        &model.detect_head.o2o_p2.as_ref().unwrap().cls.out.weight,
        1e-7,
        "detect_head.o2o.p2.cls.out",
    );

    // 2. Joint OmniTrainer run + checkpoint save/resume verifying `p2_head = true` roundtrips cleanly.
    let run_joint = TestDir::new("omni-p2-joint-run");
    let tcfg_joint = joint_cfg(1, 2, 4204);
    let mut tr =
        new_world_tr(mcfg.clone(), 4205, ds.clone(), None, tcfg_joint.clone(), Some(&run_joint)).unwrap();
    let sum = tr.run_steps(2, None, None).unwrap();
    assert_eq!(sum.steps_completed, 2);
    let ckpt = run_joint.path().join("last.folo");
    tr.save_checkpoint(&ckpt, sum.epochs_completed as u64).unwrap();
    let (meta, _) = inspect_omni_checkpoint(&ckpt).unwrap();
    assert!(meta.model.p2_head);
    let mut tr_res =
        OmniTrainer::resume_with_config(&ckpt, tcfg_joint, ds, None, Some(run_joint.path().to_path_buf()))
            .unwrap();
    let sum_res = tr_res.run_steps(1, None, None).unwrap();
    assert_eq!(sum_res.steps_completed, 3);

    // 3. VisionOnly OmniTrainer run + `diagnose_omni_vision_dataset` strides check with `p2_head = true`.
    let yolo_dir = TestDir::new("omni-p2-yolo");
    let (train_yds, val_yds, vis_base_cfg) = make_tiny_vision_ds(&yolo_dir, 10, 32, 4206);
    let vis_cfg = vis_base_cfg.with_p2_head(true).with_o2o_head(true);
    let tcfg_vis = vision_cfg(1, 2, 4207);
    let mut tr_vis = new_vision_tr(vis_cfg.clone(), 4208, train_yds, None, tcfg_vis, None).unwrap();
    let vsum = tr_vis.run_steps(2, None, None).unwrap();
    assert_eq!(vsum.steps_completed, 2);

    let diag_model = FoloOmniModel::new(vis_cfg, &mut Rng::seed(4209)).unwrap();
    diag_model.eval();
    let diag_cfg = OmniDiagnoseConfig { batch_size: 2, max_images: Some(2), ..OmniDiagnoseConfig::default() };
    let drep = diagnose_omni_vision_dataset(&diag_model, val_yds, "val", &diag_cfg).unwrap();
    assert_eq!(drep.strides, vec![4, 8, 16, 32]);
    assert_eq!(drep.num_images, 2);
    assert!(drep.o2o_assign.is_some());
}
