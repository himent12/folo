//! Training & warm-start transfer integration tests for opt-in stride-4 `P2` head (`p2_head = true`):
//! 1. `--transfer-from` from a `p2_head = false` omni checkpoint loads ALL `p3..p5` + encoder +
//!    dynamics + bridge tensors and skips ONLY `neck.out2_*` and `detect_head.*.p2.*`.
//! 2. `--transfer-from` from a `folo-vision` v2 (`FoloV2Model`, `[8, 16, 32]`) checkpoint into a
//!    `p2_head = true` Nano model transfers `p3..p5` head weights and leaves `neck.out2_*` and
//!    `detect_head.*.p2.*` untouched.
//! 3. Short Joint & VisionOnly training with `p2_head = true` (`subcell_weight > 0`,
//!    `feature_style_jitter_prob > 0`, `o2o_head = true`) verifies finite loss, non-zero P2 grads,
//!    and checkpoint save/resume roundtrip.

use folo_vision::model::v2::{FoloV2Config, FoloV2Model};

use crate::prelude::*;
use crate::{set_fields, *};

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
    let assert_map_eq = |a: &std::collections::BTreeMap<String, Vec<u32>>,
                         b: &std::collections::BTreeMap<String, Vec<u32>>,
                         names: &[String]| {
        for n in names {
            assert_eq!(a.get(n).unwrap(), b.get(n).unwrap(), "tensor `{n}` mismatch");
        }
    };

    // 1. p2_head=false -> p2_head=true loads all non-P2 tensors; skips only P2 tensors.
    let src_cfg = tiny_arena_model_cfg(2, 8).with_o2o_head(true).with_iou_head(true);
    let src_model = new_model(src_cfg.clone(), 4101);
    let src_path = dir.path().join("omni_no_p2.folo");
    save_omni_euler(&src_path, &src_model, 1);

    let dst_model = new_model(src_cfg.with_p2_head(true), 4102);
    let (dst_before, src_bits) = (tensor_bits_map(&dst_model), tensor_bits_map(&src_model));
    let rep = transfer_from_world_or_vision(&dst_model, &src_path).unwrap();
    assert!(rep.source_task == "omni" && rep.loaded == src_bits.len() && !rep.skipped_names.is_empty());
    assert!(rep.skipped_names.iter().all(|n| is_p2_only_tensor(n)));
    let dst_after = tensor_bits_map(&dst_model);
    assert_map_eq(&dst_after, &src_bits, &src_bits.keys().cloned().collect::<Vec<_>>());
    assert_map_eq(&dst_after, &dst_before, &rep.skipped_names);

    // 1b. Reverse transfer (p2_head=true -> false): loads every destination tensor bit-exact.
    let p2_src_path = dir.path().join("omni_with_p2.folo");
    save_omni_euler(&p2_src_path, &dst_model, 1);
    let rev_dst = new_model(src_model.config().clone(), 4103);
    let rev_rep = transfer_from_world_or_vision(&rev_dst, &p2_src_path).unwrap();
    assert!(
        rev_rep.source_task == "omni" && rev_rep.loaded == src_bits.len() && rev_rep.skipped_names.is_empty()
    );
    let rev_after = tensor_bits_map(&rev_dst);
    assert_map_eq(&rev_after, &dst_after, &rev_after.keys().cloned().collect::<Vec<_>>());

    // 2. FoloV2Model -> p2_head=true Nano transfers p3..p5 and leaves P2 untouched.
    let v2 =
        FoloV2Model::with_rng(FoloV2Config::new("n", 4).unwrap().with_spd_stem(false), &mut Rng::seed(4110))
            .unwrap();
    let v2_path = dir.path().join("folo_v2_n.folo");
    v2.save(&v2_path).unwrap();
    let assert_p2_untouched = |before: &std::collections::BTreeMap<String, Vec<u32>>, m: &FoloOmniModel| {
        let p2_keys: Vec<_> = before.keys().filter(|n| is_p2_only_tensor(n)).cloned().collect();
        assert_map_eq(&tensor_bits_map(m), before, &p2_keys);
    };
    let nano_p2 = new_model(
        OmniModelConfig::new(OmniScale::Nano, [32, 32], 4, 2, disc_act(4)).with_p2_head(true),
        4111,
    );
    let nano_before = tensor_bits_map(&nano_p2);
    let v2_rep = transfer_from_world_or_vision(&nano_p2, &v2_path).unwrap();
    assert!(
        v2_rep.source_task == "detect"
            && v2_rep.loaded_names.iter().any(|n| n.starts_with("detect_head.box.p3."))
            && v2_rep.loaded_names.iter().any(|n| n.starts_with("detect_head.cls.p5."))
            && !v2_rep.loaded_names.iter().any(|n| is_p2_only_tensor(n))
    );
    assert_p2_untouched(&nano_before, &nano_p2);

    // 1c. dfl_margin 0 -> 2 skips all 16 box/iou output tensors across p2..p5.
    let p2_m2 = new_model(dst_model.config().clone().with_dfl_margin(2), 4104);
    let p2_m2_before = tensor_bits_map(&p2_m2);
    let m2_rep = transfer_from_world_or_vision(&p2_m2, &p2_src_path).unwrap();
    assert!(m2_rep.source_task == "omni" && m2_rep.skipped_names.len() == 16);
    for (lvl, slot, p) in ["p2", "p3", "p4", "p5"].into_iter().flat_map(|l| {
        ["out", "iou_out"]
            .into_iter()
            .flat_map(move |s| ["weight", "bias"].into_iter().map(move |p| (l, s, p)))
    }) {
        assert!(m2_rep.skipped_names.contains(&format!("detect_head.box.{lvl}.{slot}.{p}")));
    }
    let p2_m2_after = tensor_bits_map(&p2_m2);
    assert_map_eq(&p2_m2_after, &p2_m2_before, &m2_rep.skipped_names);
    assert_map_eq(
        &p2_m2_after,
        &dst_after,
        &[
            "neck.out2_proj.conv.weight",
            "detect_head.cls.p2.out.weight",
            "detect_head.box.p2.conv0.conv.weight",
        ]
        .map(str::to_string),
    );

    // 2b. FoloV2Model (dfl_margin=0) -> p2_head=true Nano (dfl_margin=2).
    let nano_p2_m2 = new_model(nano_p2.config().clone().with_dfl_margin(2), 4112);
    let nano_p2_m2_before = tensor_bits_map(&nano_p2_m2);
    let v2_m2_rep = transfer_from_world_or_vision(&nano_p2_m2, &v2_path).unwrap();
    assert!(
        v2_m2_rep.source_task == "detect"
            && v2_m2_rep.loaded_names.iter().any(|n| n.starts_with("detect_head.box.p3.conv"))
            && !v2_m2_rep.loaded_names.iter().any(
                |n| n.starts_with("detect_head.box.") && (n.contains(".out.") || n.contains(".iou_out."))
            )
    );
    assert_p2_untouched(&nano_p2_m2_before, &nano_p2_m2);
}

#[test]
fn p2_head_training_grads_joint_vision_only_and_resume() {
    let dir = TestDir::new("omni-p2-train");
    let mcfg = tiny_arena_model_cfg(2, 8).with_p2_head(true).with_o2o_head(true);
    let model = new_model(mcfg.clone(), 4201);
    let ds = make_arena_world_ds(&dir, 3, 6, true, 4202);
    let obj = OmniObjective::new(
        set_fields!(OmniObjectiveConfig::default(); subcell_weight = 0.5, feature_style_jitter_prob = 1.0),
    )
    .unwrap();
    let mut rng = Rng::seed(4203);
    let x = Tensor::randn([2, 3, 32, 32], 0.0, 0.4, &mut rng);
    let targets = [
        [0.0, 0.0, 0.35, 0.35, 0.25, 0.25],
        [0.0, 1.0, 0.70, 0.70, 0.08, 0.08],
        [1.0, 2.0, 0.40, 0.40, 0.25, 0.25],
    ];
    let loss_out = obj.compute_vision_only_step_with_rng(&model, &x, &targets, 0.5, Some(&mut rng)).unwrap();
    assert!(loss_out.total.item::<f32>().unwrap().is_finite());
    let grads = loss_out.total.backward().unwrap();
    assert_param_grads_nonzero(
        &model,
        &grads,
        &[
            "neck.out2_proj.conv.weight",
            "neck.out2_res.conv1.weight",
            "detect_head.box.p2.out.weight",
            "detect_head.cls.p2.out.weight",
            "detect_head.o2o.p2.cls.out.weight",
        ],
        1e-7,
    );

    let run_joint = TestDir::new("omni-p2-joint-run");
    let tcfg_joint = joint_cfg(1, 2, 4204);
    let mut tr = new_world_tr(mcfg, 4205, ds.clone(), None, tcfg_joint.clone(), Some(&run_joint)).unwrap();
    let sum = tr.run_steps(2, None, None).unwrap();
    assert_eq!(sum.steps_completed, 2);
    let ckpt = run_joint.path().join("last.folo");
    tr.save_checkpoint(&ckpt, sum.epochs_completed as u64).unwrap();
    assert!(inspect_omni_checkpoint(&ckpt).unwrap().0.model.p2_head);
    let mut tr_res = resume_world_cfg(&ckpt, tcfg_joint, ds, None, Some(&run_joint));
    assert_eq!(tr_res.run_steps(1, None, None).unwrap().steps_completed, 3);

    let yolo_dir = TestDir::new("omni-p2-yolo");
    let (train_yds, val_yds, vis_base_cfg) = make_tiny_vision_ds(&yolo_dir, 10, 32, 4206);
    let vis_cfg = vis_base_cfg.with_p2_head(true).with_o2o_head(true);
    assert_eq!(
        new_vision_tr(vis_cfg.clone(), 4208, train_yds, None, vision_cfg(1, 2, 4207), None)
            .unwrap()
            .run_steps(2, None, None)
            .unwrap()
            .steps_completed,
        2
    );

    let diag_model = new_model(vis_cfg, 4209);
    diag_model.eval();
    let drep = diagnose_omni_vision_dataset(
        &diag_model,
        val_yds,
        "val",
        &OmniDiagnoseConfig { batch_size: 2, max_images: Some(2), ..Default::default() },
    )
    .unwrap();
    assert!(drep.strides == vec![4, 8, 16, 32] && drep.num_images == 2 && drep.o2o_assign.is_some());
}
