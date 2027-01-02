//! Integration tests for multi-timescale memory, object-grounded `MemoryWriteGate`,
//! `.folo` backward compatibility, fused neck feedback, and 300-frame full-occlusion
//! `PersistentObjectSlot` survival in `TemporalDetectEngine`.

use crate::common::{prelude::*, *};
use folo_core::testing::{GradCheck, grad_check_with};

#[test]
fn config_validation_and_folo_backward_compat_roundtrip() {
    let base = tiny_cfg(32, 32, 2, 2).with_memory_channels(8);
    assert_json_omits_and_roundtrips(&base, &["memory_horizon_steps", "memory_object_gating"]);
    let valid_h900 = base.clone().with_memory_horizon_steps(900).with_memory_object_gating(true);
    assert!(!base.same_architecture(&valid_h900));

    let legacy_model = new_model(base.clone(), 701);
    assert!(!legacy_model.named_tensors().iter().any(|nt| nt.name.contains("memory_gate")));
    let (legacy_loaded, loaded_meta) = roundtrip_omni_bytes(&legacy_model, OdeSolver::Euler, 1, None);
    assert_eq!(
        (loaded_meta.model, legacy_loaded.named_tensors().len()),
        (base, legacy_model.named_tensors().len())
    );

    let gated_model = new_model(valid_h900.clone(), 702);
    assert!(gated_model.named_tensors().iter().any(|nt| nt.name.starts_with("dynamics.mid.memory_gate.")));
    let (gated_loaded, gated_meta) = roundtrip_omni_bytes(&gated_model, OdeSolver::Euler, 1, None);
    assert_eq!(
        (gated_meta.model, gated_loaded.named_tensors().len()),
        (valid_h900, gated_model.named_tensors().len())
    );

    let mut rng = Rng::seed(703);
    let (x_t, ctx) = (randn([1, 3, 32, 32], 0.5, &mut rng), randn([1, 6, 32, 32], 0.5, &mut rng));
    let (t, tau, act) = (t_f32(&[0.25], [1]), Tensor::zeros([1]), t_u32(&[1, 2], [1, 2]));
    gated_model.eval();
    let _ng = no_grad();
    let (a, b) = (
        vel_step(&gated_model, &x_t, &ctx, &t, &tau, &act, None, None, false),
        vel_step(&gated_loaded, &x_t, &ctx, &t, &tau, &act, None, None, false),
    );
    assert_pairs_bits_eq(&[
        (&a.velocity, &b.velocity, "gated reload velocity"),
        (a.memory_out.as_ref().unwrap(), b.memory_out.as_ref().unwrap(), "gated reload memory"),
    ]);
}

#[test]
fn memory_write_gate_zero_init_parity_and_grad_check() {
    let mut rng = Rng::seed(801);
    let gate = MemoryWriteGate::new(16, 4, &mut rng).unwrap();
    let (mid1, prior_spatial) = (randn([2, 16, 4, 4], 0.5, &mut rng), randn([2, 16, 4, 4], 1.5, &mut rng));
    {
        let _ng = no_grad();
        let (mid_out, wg) = gate.forward(&mid1, &prior_spatial).unwrap();
        assert_bits_eq(&mid_out, &mid1, "MemoryWriteGate step-0");
        assert!(wg.dims() == [2, 1, 4, 4] && to_cpu_f32(&wg).iter().all(|&v| (v - 0.5).abs() < 1e-6));
    }

    let cfg = tiny_cfg(32, 32, 2, 2)
        .with_memory_channels(8)
        .with_memory_horizon_steps(300)
        .with_memory_object_gating(true);
    let model = FoloOmniModel::new(cfg, &mut rng).unwrap();
    {
        let _ng = no_grad();
        let (x_t, ctx) = (randn([1, 3, 32, 32], 0.5, &mut rng), randn([1, 6, 32, 32], 0.5, &mut rng));
        let (t, tau, act) = (t_f32(&[0.25], [1]), t_f32(&[0.2], [1]), t_u32(&[0, 1], [1, 2]));
        let out = vel_step(&model, &x_t, &ctx, &t, &tau, &act, None, None, false);
        let exp_v = ctx
            .narrow(1, 3, 3)
            .unwrap()
            .mul_scalar(0.8)
            .unwrap()
            .sub(&x_t)
            .unwrap()
            .div_scalar(0.75)
            .unwrap();
        close(&out.velocity, &exp_v, 1e-6, "gated omni step-0 velocity");
        assert_eq!(out.memory_out.as_ref().unwrap().dtype(), DType::F32);
    }

    for (dst, std) in [
        (&gate.prior_proj.weight, 0.25),
        (gate.prior_proj.bias.as_ref().unwrap(), 0.1),
        (&gate.gate_conv.weight, 0.25),
        (gate.gate_conv.bias.as_ref().unwrap(), 0.1),
    ] {
        copy_no_grad(dst, &randn(dst.dims(), std, &mut rng));
    }
    let (wm, wg_w) = (randn([1, 16, 2, 2], 0.4, &mut rng), randn([1, 1, 2, 2], 0.4, &mut rng));
    let (m_in, p_in) = (randn([1, 16, 2, 2], 0.5, &mut rng), randn([1, 16, 2, 2], 0.5, &mut rng));
    grad_check_with(
        |ins| {
            let (mo, wgo) = gate.forward(&ins[0], &ins[1]).map_err(|e| map_err("MemoryWriteGate", e))?;
            mo.mul(&wm)?.sum_all()?.add(&wgo.mul(&wg_w)?.sum_all()?)
        },
        &[m_in, p_in],
        &GradCheck { eps: 5e-3, atol: 3e-3, rtol: 3e-2, max_checks: 12, seed: 802 },
    )
    .unwrap();

    with_named_params(&model, |name, p| {
        if ["spatial_proj.", "prior_proj.", "gate_conv.", "fuse_out.", "out_conv."]
            .iter()
            .any(|k| name.contains(k))
        {
            p.copy_from(&randn(p.dims(), 0.2, &mut rng)).unwrap();
        }
    });
    let (x_t, ctx) = (randn([1, 3, 32, 32], 0.4, &mut rng), randn([1, 6, 32, 32], 0.4, &mut rng));
    let (t, tau, act, h0) =
        (t_f32(&[0.25], [1]), Tensor::zeros([1]), t_u32(&[0, 1], [1, 2]), randn([1, 8, 4, 4], 0.4, &mut rng));
    let out = vel_step(&model, &x_t, &ctx, &t, &tau, &act, Some(&h0), None, false);
    let grads = sq_mean_sum(&[&out.velocity, out.memory_out.as_ref().unwrap()]).backward().unwrap();
    let gate_params: Vec<_> = model
        .named_parameters()
        .into_iter()
        .filter(|(n, _)| n.starts_with("dynamics.mid.memory_gate."))
        .collect();
    assert!(gate_params.len() >= 6);
    for (name, p) in gate_params {
        assert_grad_nonzero(&grads, &p, 1e-8, &name);
    }
}

fn calibrate_visible_vs_occluded_head(model: &FoloOmniModel, vis: &Image, occ: &Image) {
    let _ng = no_grad();
    let extract = |img: &Image| -> Vec<f32> {
        let x = folo_world::image_to_neg_one_tensor(img, Device::Cpu, DType::F32).unwrap();
        let (_, neck, _) = model.forward_vision(&x).unwrap();
        let cls = &model.detect_head.levels[0].cls_branch;
        cls.conv1.forward(&cls.conv0.forward(&neck.n3).unwrap()).unwrap().to_vec::<f32>().unwrap()
    };
    let (fv, fo, c_cls, hw) = (extract(vis), extract(occ), model.config().scale.spec().c_cls, 16usize);
    let (mut best_w, mut best_gap, mut best_max_occ) = (vec![0.0f32; c_cls], f32::NEG_INFINITY, 0.0f32);
    for cell in 0..hw {
        let w: Vec<f32> = (0..c_cls).map(|c| fv[c * hw + cell] - fo[c * hw + cell]).collect();
        let max_occ = (0..hw)
            .map(|k| (0..c_cls).map(|c| w[c] * fo[c * hw + k]).sum::<f32>())
            .fold(f32::NEG_INFINITY, f32::max);
        let gap = (0..c_cls).map(|c| w[c] * fv[c * hw + cell]).sum::<f32>() - max_occ;
        if gap > best_gap {
            (best_gap, best_max_occ, best_w) = (gap, max_occ, w);
        }
    }
    assert!(best_gap > 1e-4);
    let scale = 6.0 / best_gap;
    best_w.iter_mut().for_each(|v| *v *= scale);
    let p3_out = &model.detect_head.levels[0].cls_branch.out;
    p3_out.weight.copy_from(&Tensor::from_vec(best_w, [1, c_cls, 1, 1]).unwrap()).unwrap();
    p3_out.bias.as_ref().unwrap().copy_from(&Tensor::full([1], -3.0 - best_max_occ * scale)).unwrap();
    for lvl in &model.detect_head.levels[1..] {
        lvl.cls_branch.out.weight.copy_from(&Tensor::zeros(lvl.cls_branch.out.weight.dims())).unwrap();
        lvl.cls_branch.out.bias.as_ref().unwrap().copy_from(&Tensor::full([1], -8.0)).unwrap();
    }
}

#[test]
fn temporal_detect_300_frame_occlusion_persistence_and_fused_feedback() {
    let tp_def = TemporalPersistenceConfig::default();
    assert!(tp_def.clone().with_max_slots(0).validate().is_err());

    let cfg = tiny_cfg(32, 32, 1, 2)
        .with_memory_channels(8)
        .with_memory_horizon_steps(900)
        .with_memory_object_gating(true)
        .with_iou_head(false);
    let mut rng = Rng::seed(901);
    let model = FoloOmniModel::new(cfg.clone(), &mut rng).unwrap();
    with_named_params(&model, |name, p| {
        if (name.contains("predictive_gate.") && name.ends_with(".gamma"))
            || ["spatial_proj.", "cond_fc2.", "prior_proj.", "gate_conv.", "fuse_out."]
                .iter()
                .any(|k| name.contains(k))
        {
            p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.2, &mut rng)).unwrap();
        }
    });
    model.eval();

    let nms = nms_conf_iou(0.50, 0.45);
    let mut eng_def = td_eng(clone_w(&model), &nms, 0.0);
    let mut eng_no_fb = td_eng(clone_w(&model), &nms, 0.0)
        .with_persistence(tp_def.clone().with_feedback_fused_neck(false))
        .unwrap();
    let mut eng_fb = td_eng(clone_w(&model), &nms, 0.0)
        .with_persistence(tp_def.clone().with_feedback_fused_neck(true))
        .unwrap();
    let [img0, img1, img2] =
        [make_test_image(32, 32, 1), make_test_image(32, 32, 2), make_test_image(32, 32, 3)];
    let (d0, n0, f0) = (
        eng_def.reset(&img0, 7).unwrap(),
        eng_no_fb.reset(&img0, 7).unwrap(),
        eng_fb.reset(&img0, 7).unwrap(),
    );
    assert!(
        d0.persistent_objects.is_empty() && d0.detections == n0.detections && d0.detections == f0.detections
    );
    let (d1, n1, f1) = (
        eng_def.detect_next(&img1, None).unwrap(),
        eng_no_fb.detect_next(&img1, None).unwrap(),
        eng_fb.detect_next(&img1, None).unwrap(),
    );
    assert!(
        d1.used_prior
            && n1.used_prior
            && f1.used_prior
            && d1.detections == n1.detections
            && d1.anticipated_detections == n1.anticipated_detections
    );
    assert_bits_eq(eng_def.latest_prev_n3().unwrap(), eng_no_fb.latest_prev_n3().unwrap(), "no_fb prev_n3");
    assert!(tensor_max_abs(eng_fb.latest_prev_n3().unwrap(), eng_def.latest_prev_n3().unwrap()) > 1e-5);

    if let Some(dev) = gpu() {
        let _lock = gpu_plan_lock();
        let pcfg = TemporalPersistenceConfig::default().with_feedback_fused_neck(true);
        let mut gp =
            td_eng(clone_eval_on(&model, dev, DType::F32), &nms, 0.0).with_persistence(pcfg.clone()).unwrap();
        let mut ge =
            td_eng(clone_eval_on(&model, dev, DType::F32), &nms, 0.0).with_persistence(pcfg).unwrap();
        ge.set_plans_enabled(false);
        gp.reset(&img0, 7).unwrap();
        ge.reset(&img0, 7).unwrap();
        for f in [&img1, &img2, &img1] {
            let (op, oe) = (gp.detect_next(f, None).unwrap(), ge.detect_next(f, None).unwrap());
            assert_eq!(
                (op.detections.len(), op.persistent_objects.len()),
                (oe.detections.len(), oe.persistent_objects.len())
            );
        }
        close(gp.latest_prev_n3().unwrap(), ge.latest_prev_n3().unwrap(), 1e-4, "gpu fused prev_n3");
        assert!(gp.latest_memory().unwrap().dtype() == DType::F32 && gp.plan_replays() >= 1);

        if folo_core::backend::computes_f16(dev) {
            let mut gp_f16 = td_eng(clone_eval_on(&model, dev, DType::F16), &nms, 0.0)
                .with_persistence(TemporalPersistenceConfig::default().with_feedback_fused_neck(true))
                .unwrap();
            gp_f16.reset(&img0, 7).unwrap();
            for f in [&img1, &img2, &img1] {
                let _ = gp_f16.detect_next(f, None).unwrap();
                assert_eq!(gp_f16.latest_memory().unwrap().dtype(), DType::F32);
            }
            assert!(gp_f16.plan_replays() >= 1);
        }
    }

    let mut vis_img = Image::new(32, 32, [128, 128, 128]);
    vis_img.fill_rect(8, 8, 17, 17, [250, 30, 30]);
    let occ_img = Image::new(32, 32, [128, 128, 128]);
    let occ_model = new_model(cfg, 955);
    calibrate_visible_vs_occluded_head(&occ_model, &vis_img, &occ_img);
    occ_model.eval();

    let mut eng = td_eng(occ_model, &nms, 0.0)
        .with_emit_anticipated(false)
        .with_predictive_fusion(false)
        .with_persistence(tp_def.with_max_occluded_frames(5).with_feedback_fused_neck(true))
        .unwrap();
    let out0 = eng.reset(&vis_img, 42).unwrap();
    assert!(!out0.detections.is_empty() && out0.persistent_objects.len() == out0.detections.len());
    let tracked_id = out0.persistent_objects[0].slot_id;
    for occ_step in 1..=5u64 {
        let out = eng.detect_next(&occ_img, None).unwrap();
        let slot = out.persistent_objects.iter().find(|s| s.slot_id == tracked_id).unwrap();
        assert!(out.detections.is_empty() && !slot.visible && slot.occluded_frames == occ_step);
    }
    let reapp = eng.detect_next(&vis_img, None).unwrap();
    assert!(
        !reapp.detections.is_empty()
            && reapp
                .persistent_objects
                .iter()
                .any(|s| s.slot_id == tracked_id && s.visible && s.occluded_frames == 0)
    );
    for _ in 0..5 {
        assert!(
            eng.detect_next(&occ_img, None)
                .unwrap()
                .persistent_objects
                .iter()
                .any(|s| s.slot_id == tracked_id)
        );
    }
    assert!(
        !eng.detect_next(&occ_img, None).unwrap().persistent_objects.iter().any(|s| s.slot_id == tracked_id)
    );
}
