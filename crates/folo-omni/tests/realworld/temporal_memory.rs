//! Integration tests for PR-3 multi-timescale memory, object-grounded `MemoryWriteGate`,
//! `.folo` backward compatibility, fused neck feedback, and 300-frame full-occlusion
//! `PersistentObjectSlot` survival in `TemporalDetectEngine`.

use crate::common;

use common::{
    assert_bits_eq, assert_close, gpu, gpu_plan_lock, make_test_image, map_err, tiny_cfg, to_cpu_f32,
};
use folo_core::rng::Rng;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::Image;
use folo_nn::Module;
use folo_vision::nms::NmsConfig;
use folo_world::OdeSolver;

use folo_omni::{
    FoloOmniModel, MAX_PERSISTENCE_OCCLUDED_FRAMES, MemoryWriteGate, OmniModelConfig, OmniWeightsMeta,
    TemporalDetectEngine, TemporalPersistenceConfig, load_omni_weights_from_bytes,
    write_omni_weights_to_bytes,
};

#[test]
fn config_validation_and_folo_backward_compat_roundtrip() {
    let base = tiny_cfg(32, 32, 2, 2).with_memory_channels(8);
    assert_eq!((base.memory_horizon_steps, base.memory_object_gating), (0, false));
    base.validate().unwrap();

    // Default fields are omitted from serialized JSON for 100% spec-1 backward compatibility.
    let base_json = serde_json::to_string(&base).unwrap();
    assert!(!base_json.contains("memory_horizon_steps"));
    assert!(!base_json.contains("memory_object_gating"));
    let parsed_legacy: OmniModelConfig = serde_json::from_str(&base_json).unwrap();
    assert_eq!(parsed_legacy, base);

    // Valid opt-in configs.
    let valid_h4 = base.clone().with_memory_horizon_steps(4);
    let valid_h900 = base.clone().with_memory_horizon_steps(900).with_memory_object_gating(true);
    let valid_hmax = base.clone().with_memory_horizon_steps(10_000);
    for c in [&valid_h4, &valid_h900, &valid_hmax] {
        c.validate().unwrap();
    }
    assert!(!base.same_architecture(&valid_h4));
    assert!(!valid_h4.same_architecture(&valid_h900));

    // Invalid configs must fail validation cleanly.
    let invalid = [
        tiny_cfg(32, 32, 2, 2).with_memory_horizon_steps(300), // memory_channels == 0
        base.clone().with_memory_horizon_steps(1),
        base.clone().with_memory_horizon_steps(3),
        base.clone().with_memory_horizon_steps(10_001),
        tiny_cfg(32, 32, 2, 2).with_memory_object_gating(true), // memory_channels == 0
        base.clone().with_object_prior(false).with_memory_object_gating(true), // object_prior == false
    ];
    for (i, bad) in invalid.iter().enumerate() {
        assert!(bad.validate().is_err(), "invalid config #{i} should fail validation");
    }

    // Legacy .folo round-trip (no mid.memory_gate tensors).
    let legacy_model = FoloOmniModel::new(base.clone(), &mut Rng::seed(701)).unwrap();
    assert!(!legacy_model.named_tensors().iter().any(|nt| nt.name.contains("memory_gate")));
    let legacy_meta = OmniWeightsMeta::new(base.clone(), OdeSolver::Euler, 1, None).unwrap();
    let legacy_bytes = write_omni_weights_to_bytes(&legacy_model, &legacy_meta, None).unwrap();
    let (legacy_loaded, loaded_meta) = load_omni_weights_from_bytes(legacy_bytes).unwrap();
    assert_eq!(loaded_meta.model, base);
    assert_eq!(legacy_loaded.named_tensors().len(), legacy_model.named_tensors().len());

    // New multi-timescale + object-gated .folo save/reload round-trip.
    let gated_model = FoloOmniModel::new(valid_h900.clone(), &mut Rng::seed(702)).unwrap();
    assert!(gated_model.named_tensors().iter().any(|nt| nt.name.starts_with("dynamics.mid.memory_gate.")));
    let gated_meta = OmniWeightsMeta::new(valid_h900.clone(), OdeSolver::Euler, 1, None).unwrap();
    let gated_bytes = write_omni_weights_to_bytes(&gated_model, &gated_meta, None).unwrap();
    let (gated_loaded, gated_loaded_meta) = load_omni_weights_from_bytes(gated_bytes).unwrap();
    assert_eq!(gated_loaded_meta.model, valid_h900);
    assert_eq!(gated_loaded.named_tensors().len(), gated_model.named_tensors().len());

    let mut rng = Rng::seed(703);
    let x_t = Tensor::randn([1, 3, 32, 32], 0.0, 0.5, &mut rng);
    let ctx = Tensor::randn([1, 6, 32, 32], 0.0, 0.5, &mut rng);
    let t = Tensor::from_slice(&[0.25f32], [1]).unwrap();
    let tau = Tensor::from_slice(&[0.0f32], [1]).unwrap();
    let act = Tensor::from_slice(&[1u32, 2], [1, 2]).unwrap();
    gated_model.eval();
    let _ng = no_grad();
    let a = gated_model.predict_velocity_omni(&x_t, &ctx, &t, &tau, &act, None, None, false).unwrap();
    let b = gated_loaded.predict_velocity_omni(&x_t, &ctx, &t, &tau, &act, None, None, false).unwrap();
    assert_bits_eq(&a.velocity, &b.velocity, "gated reload velocity");
    assert_bits_eq(a.memory_out.as_ref().unwrap(), b.memory_out.as_ref().unwrap(), "gated reload memory");
}

#[test]
fn memory_write_gate_zero_init_parity_and_grad_check() {
    let mut rng = Rng::seed(801);
    let gate = MemoryWriteGate::new(16, 4, &mut rng).unwrap();
    let mid1 = Tensor::randn([2, 16, 4, 4], 0.0, 0.5, &mut rng);
    let prior_spatial = Tensor::randn([2, 16, 4, 4], 0.0, 1.5, &mut rng);

    // Step-0 zero-init invariants: mid1_out is bit-identical to mid1 and write_gate == 0.5.
    {
        let _ng = no_grad();
        let (mid_out, wg) = gate.forward(&mid1, &prior_spatial).unwrap();
        assert_bits_eq(&mid_out, &mid1, "MemoryWriteGate step-0 mid1_out");
        assert_eq!(wg.dims(), [2, 1, 4, 4]);
        assert!(to_cpu_f32(&wg).iter().all(|&v| (v - 0.5).abs() < 1e-6));
    }

    // Full FoloOmniModel step-0 parity with memory_horizon_steps + memory_object_gating enabled.
    let cfg = tiny_cfg(32, 32, 2, 2)
        .with_memory_channels(8)
        .with_memory_horizon_steps(300)
        .with_memory_object_gating(true);
    let model = FoloOmniModel::new(cfg, &mut rng).unwrap();
    {
        let _ng = no_grad();
        let x_t = Tensor::randn([1, 3, 32, 32], 0.0, 0.5, &mut rng);
        let ctx = Tensor::randn([1, 6, 32, 32], 0.0, 0.5, &mut rng);
        let t = Tensor::from_slice(&[0.25f32], [1]).unwrap();
        let tau = Tensor::from_slice(&[0.2f32], [1]).unwrap();
        let act = Tensor::from_slice(&[0u32, 1], [1, 2]).unwrap();
        let out = model.predict_velocity_omni(&x_t, &ctx, &t, &tau, &act, None, None, false).unwrap();
        let expected_x1 = ctx.narrow(1, 3, 3).unwrap().mul_scalar(0.8).unwrap();
        let expected_v = expected_x1.sub(&x_t).unwrap().div_scalar(0.75).unwrap();
        assert_close(&out.velocity, &expected_v, 1e-6, 1e-6, "gated omni step-0 velocity");
        assert_eq!(out.memory_out.as_ref().unwrap().dtype(), DType::F32);
    }

    // Perturb zero-init projections and run finite-difference gradient check on MemoryWriteGate.
    {
        let _ng = no_grad();
        gate.prior_proj.weight.copy_from(&Tensor::randn([16, 16, 1, 1], 0.0, 0.25, &mut rng)).unwrap();
        gate.prior_proj.bias.as_ref().unwrap().copy_from(&Tensor::randn([16], 0.0, 0.1, &mut rng)).unwrap();
        gate.gate_conv.weight.copy_from(&Tensor::randn([1, 32, 1, 1], 0.0, 0.25, &mut rng)).unwrap();
        gate.gate_conv.bias.as_ref().unwrap().copy_from(&Tensor::randn([1], 0.0, 0.1, &mut rng)).unwrap();
    }
    let wm = Tensor::randn([1, 16, 2, 2], 0.0, 0.4, &mut rng);
    let wg_w = Tensor::randn([1, 1, 2, 2], 0.0, 0.4, &mut rng);
    let m_in = Tensor::randn([1, 16, 2, 2], 0.0, 0.5, &mut rng);
    let p_in = Tensor::randn([1, 16, 2, 2], 0.0, 0.5, &mut rng);
    let opts = GradCheck { eps: 5e-3, atol: 3e-3, rtol: 3e-2, max_checks: 12, seed: 802 };
    grad_check_with(
        |ins| {
            let (mo, wgo) = gate.forward(&ins[0], &ins[1]).map_err(|e| map_err("MemoryWriteGate", e))?;
            mo.mul(&wm)?.sum_all()?.add(&wgo.mul(&wg_w)?.sum_all()?)
        },
        &[m_in, p_in],
        &opts,
    )
    .unwrap();

    // Verify gradients flow into every `mid.memory_gate.*` parameter inside FoloOmniModel.
    {
        let _ng = no_grad();
        for (name, p) in model.named_parameters() {
            if name.contains("spatial_proj.")
                || name.contains("prior_proj.")
                || name.contains("gate_conv.")
                || name.contains("fuse_out.")
                || name.contains("out_conv.")
            {
                p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.2, &mut rng)).unwrap();
            }
        }
    }
    let x_t = Tensor::randn([1, 3, 32, 32], 0.0, 0.4, &mut rng);
    let ctx = Tensor::randn([1, 6, 32, 32], 0.0, 0.4, &mut rng);
    let t = Tensor::from_slice(&[0.25f32], [1]).unwrap();
    let tau = Tensor::from_slice(&[0.0f32], [1]).unwrap();
    let act = Tensor::from_slice(&[0u32, 1], [1, 2]).unwrap();
    let h0 = Tensor::randn([1, 8, 4, 4], 0.0, 0.4, &mut rng);
    let out = model.predict_velocity_omni(&x_t, &ctx, &t, &tau, &act, Some(&h0), None, false).unwrap();
    let loss = out
        .velocity
        .square()
        .unwrap()
        .mean_all()
        .unwrap()
        .add(&out.memory_out.as_ref().unwrap().square().unwrap().mean_all().unwrap())
        .unwrap();
    let grads = loss.backward().unwrap();
    let mut gate_param_count = 0usize;
    for (name, p) in model.named_parameters() {
        if name.starts_with("dynamics.mid.memory_gate.") {
            gate_param_count += 1;
            let gv =
                grads.get(&p).unwrap_or_else(|| panic!("missing grad for {name}")).to_vec::<f32>().unwrap();
            assert!(gv.iter().all(|v| v.is_finite()), "non-finite grad on {name}");
            assert!(gv.iter().any(|v| v.abs() > 1e-8), "zero grad on {name}");
        }
    }
    assert!(gate_param_count >= 6, "expected >= 6 MemoryWriteGate params, found {gate_param_count}");
}

fn make_target_frame(cx: usize, cy: usize, half: usize) -> Image {
    let mut data = vec![128u8; 32 * 32 * 3];
    for y in cy.saturating_sub(half)..=(cy + half).min(31) {
        for x in cx.saturating_sub(half)..=(cx + half).min(31) {
            let off = (y * 32 + x) * 3;
            data[off] = 250;
            data[off + 1] = 30;
            data[off + 2] = 30;
        }
    }
    Image { width: 32, height: 32, data }
}

fn make_blank_frame() -> Image {
    Image { width: 32, height: 32, data: vec![128u8; 32 * 32 * 3] }
}

/// Calibrate `detect_head` P3/P4/P5 final classification layer so `visible_img` yields a single
/// high-confidence detection (> 0.85) while `occluded_img` yields zero detections (< 0.05) across
/// arbitrary `nms.conf = 0.50` thresholds, without changing model architecture.
fn calibrate_visible_vs_occluded_head(model: &FoloOmniModel, visible_img: &Image, occluded_img: &Image) {
    let _ng = no_grad();
    let x_vis = folo_world::image_to_neg_one_tensor(visible_img, Device::Cpu, DType::F32).unwrap();
    let x_occ = folo_world::image_to_neg_one_tensor(occluded_img, Device::Cpu, DType::F32).unwrap();

    let extract_p3_cls_feat = |x: &Tensor| -> Tensor {
        let (_, neck, _) = model.forward_vision(x).unwrap();
        let cls = &model.detect_head.levels[0].cls_branch;
        cls.conv1.forward(&cls.conv0.forward(&neck.n3).unwrap()).unwrap()
    };
    let fv = extract_p3_cls_feat(&x_vis).to_vec::<f32>().unwrap();
    let fo = extract_p3_cls_feat(&x_occ).to_vec::<f32>().unwrap();
    let c_cls = model.config().scale.spec().c_cls;
    let hw = 4 * 4;
    let mut best_w = vec![0.0f32; c_cls];
    let mut best_gap = f32::NEG_INFINITY;
    let mut best_max_occ = 0.0f32;
    for cell in 0..hw {
        let mut w = vec![0.0f32; c_cls];
        for c in 0..c_cls {
            w[c] = fv[c * hw + cell] - fo[c * hw + cell];
        }
        let max_occ = (0..hw)
            .map(|k| (0..c_cls).map(|c| w[c] * fo[c * hw + k]).sum::<f32>())
            .fold(f32::NEG_INFINITY, f32::max);
        let vis_val: f32 = (0..c_cls).map(|c| w[c] * fv[c * hw + cell]).sum();
        let gap = vis_val - max_occ;
        if gap > best_gap {
            best_gap = gap;
            best_max_occ = max_occ;
            best_w = w;
        }
    }
    assert!(best_gap > 1e-4, "visible and occluded P3 features must separate cleanly, gap={best_gap}");
    let scale = 6.0 / best_gap;
    for v in &mut best_w {
        *v *= scale;
    }
    // Every cell on `occ_img` has logit <= -3.0 (sigmoid <= 0.047); target cell on `vis_img` >= +3.0 (sigmoid >= 0.953).
    let b_p3 = -3.0 - best_max_occ * scale;
    let p3_out = &model.detect_head.levels[0].cls_branch.out;
    p3_out.weight.copy_from(&Tensor::from_vec(best_w, [1, c_cls, 1, 1]).unwrap()).unwrap();
    p3_out.bias.as_ref().unwrap().copy_from(&Tensor::from_vec(vec![b_p3], [1]).unwrap()).unwrap();
    for lvl in &model.detect_head.levels[1..] {
        lvl.cls_branch.out.weight.copy_from(&Tensor::zeros(lvl.cls_branch.out.weight.dims())).unwrap();
        lvl.cls_branch
            .out
            .bias
            .as_ref()
            .unwrap()
            .copy_from(&Tensor::from_vec(vec![-8.0f32], [1]).unwrap())
            .unwrap();
    }
}

#[test]
fn temporal_detect_300_frame_occlusion_persistence_and_fused_feedback() {
    // 1. Validate TemporalPersistenceConfig bounds.
    TemporalPersistenceConfig::default().validate().unwrap();
    TemporalPersistenceConfig::default()
        .with_max_occluded_frames(MAX_PERSISTENCE_OCCLUDED_FRAMES)
        .validate()
        .unwrap();
    assert!(
        TemporalPersistenceConfig::default()
            .with_max_occluded_frames(MAX_PERSISTENCE_OCCLUDED_FRAMES + 1)
            .validate()
            .is_err()
    );
    assert!(TemporalPersistenceConfig::default().with_max_slots(0).validate().is_err());
    assert!(TemporalPersistenceConfig::default().with_match_iou(1.5).validate().is_err());
    assert!(TemporalPersistenceConfig::default().with_velocity_damping(f32::NAN).validate().is_err());

    // 2. Verify fused neck feedback (`feedback_fused_neck`) parity & feedback behavior.
    let cfg = tiny_cfg(32, 32, 1, 2)
        .with_memory_channels(8)
        .with_memory_horizon_steps(900)
        .with_memory_object_gating(true)
        .with_iou_head(false);
    let mut rng = Rng::seed(901);
    let model = FoloOmniModel::new(cfg.clone(), &mut rng).unwrap();
    {
        let _ng = no_grad();
        for (name, p) in model.named_parameters() {
            if name.contains("predictive_gate.") && name.ends_with(".gamma")
                || name.contains("spatial_proj.")
                || name.contains("cond_fc2.")
                || name.contains("prior_proj.")
                || name.contains("gate_conv.")
                || name.contains("fuse_out.")
            {
                p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.2, &mut rng)).unwrap();
            }
        }
    }
    model.eval();

    let nms = NmsConfig { conf: 0.50, iou: 0.45, ..NmsConfig::default() };
    let mut eng_default =
        TemporalDetectEngine::new(model.clone_weights().unwrap(), nms.clone(), 0.0).unwrap();
    let mut eng_no_fb = TemporalDetectEngine::new(model.clone_weights().unwrap(), nms.clone(), 0.0)
        .unwrap()
        .with_persistence(TemporalPersistenceConfig::default().with_feedback_fused_neck(false))
        .unwrap();
    let mut eng_fb = TemporalDetectEngine::new(model.clone_weights().unwrap(), nms.clone(), 0.0)
        .unwrap()
        .with_persistence(TemporalPersistenceConfig::default().with_feedback_fused_neck(true))
        .unwrap();

    let img0 = make_test_image(32, 32, 1);
    let img1 = make_test_image(32, 32, 2);
    let img2 = make_test_image(32, 32, 3);
    let d0 = eng_default.reset(&img0, 7).unwrap();
    let n0 = eng_no_fb.reset(&img0, 7).unwrap();
    let f0 = eng_fb.reset(&img0, 7).unwrap();
    assert!(d0.persistent_objects.is_empty());
    assert_eq!(d0.detections, n0.detections);
    assert_eq!(d0.detections, f0.detections);

    let d1 = eng_default.detect_next(&img1, None).unwrap();
    let n1 = eng_no_fb.detect_next(&img1, None).unwrap();
    let f1 = eng_fb.detect_next(&img1, None).unwrap();
    assert!(d1.used_prior && n1.used_prior && f1.used_prior);
    assert!(d1.persistent_objects.is_empty());
    assert_eq!(d1.detections, n1.detections);
    assert_eq!(d1.anticipated_detections, n1.anticipated_detections);
    assert_bits_eq(
        eng_default.latest_prev_n3().unwrap(),
        eng_no_fb.latest_prev_n3().unwrap(),
        "feedback_fused_neck=false matches default prev_n3",
    );
    // With feedback_fused_neck=true and non-zero predictive_gate, latest_prev_n3 carries fused neck!
    let diff_fb: f32 = to_cpu_f32(eng_fb.latest_prev_n3().unwrap())
        .iter()
        .zip(to_cpu_f32(eng_default.latest_prev_n3().unwrap()))
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(diff_fb > 1e-5, "feedback_fused_neck=true should store fused neck n3, max_diff={diff_fb}");

    // GPU eager vs GPU-planned parity with feedback_fused_neck=true & memory_horizon_steps=900.
    if let Some(dev) = gpu() {
        let _lock = gpu_plan_lock();
        let mut gm_plan = model.clone_weights().unwrap();
        gm_plan.to_device(dev).unwrap();
        gm_plan.eval();
        let gm_eager = gm_plan.clone_weights().unwrap();
        gm_eager.eval();
        let pcfg = TemporalPersistenceConfig::default().with_feedback_fused_neck(true);
        let mut gp = TemporalDetectEngine::new(gm_plan, nms.clone(), 0.0)
            .unwrap()
            .with_persistence(pcfg.clone())
            .unwrap();
        let mut ge =
            TemporalDetectEngine::new(gm_eager, nms.clone(), 0.0).unwrap().with_persistence(pcfg).unwrap();
        ge.set_plans_enabled(false);
        gp.reset(&img0, 7).unwrap();
        ge.reset(&img0, 7).unwrap();
        let gp1 = gp.detect_next(&img1, None).unwrap();
        let ge1 = ge.detect_next(&img1, None).unwrap();
        let gp2 = gp.detect_next(&img2, None).unwrap();
        let ge2 = ge.detect_next(&img2, None).unwrap();
        let gp3 = gp.detect_next(&img1, None).unwrap();
        let ge3 = ge.detect_next(&img1, None).unwrap();
        assert_eq!(gp1.detections.len(), ge1.detections.len());
        assert_eq!(gp2.detections.len(), ge2.detections.len());
        assert_eq!(gp3.detections.len(), ge3.detections.len());
        assert_eq!(gp3.persistent_objects.len(), ge3.persistent_objects.len());
        assert_close(
            gp.latest_prev_n3().unwrap(),
            ge.latest_prev_n3().unwrap(),
            1e-4,
            1e-4,
            "gpu fused prev_n3",
        );
        assert_eq!(gp.latest_memory().unwrap().dtype(), DType::F32);
        assert!(
            gp.plan_replays() >= 1,
            "expected GPU plan replay on frame 3, refusal={:?}",
            gp.plan_refusal()
        );

        // Toggling feedback_fused_neck mid-stream preserves existing slot IDs and isolates GPU plan keys.
        let before_ids: Vec<u64> = gp.persistent_objects().iter().map(|s| s.slot_id).collect();
        gp.set_persistence(Some(TemporalPersistenceConfig::default().with_feedback_fused_neck(false)))
            .unwrap();
        assert_eq!(
            gp.persistent_objects().iter().map(|s| s.slot_id).collect::<Vec<_>>(),
            before_ids,
            "set_persistence must preserve live slots and ID counter when persistence remains enabled"
        );
        let _ = gp.detect_next(&img2, None).unwrap();

        // GPU F16 weights + strict F32 recurrent memory carry under ForwardPlans replay.
        if folo_core::backend::computes_f16(dev) {
            let mut gm_f16 = model.clone_weights().unwrap();
            gm_f16.to_dtype(DType::F16).unwrap();
            gm_f16.to_device(dev).unwrap();
            gm_f16.eval();
            let mut gp_f16 = TemporalDetectEngine::new(gm_f16, nms.clone(), 0.0)
                .unwrap()
                .with_persistence(TemporalPersistenceConfig::default().with_feedback_fused_neck(true))
                .unwrap();
            gp_f16.reset(&img0, 7).unwrap();
            for f in [&img1, &img2, &img1] {
                let _ = gp_f16.detect_next(f, None).unwrap();
                assert_eq!(
                    gp_f16.latest_memory().unwrap().dtype(),
                    DType::F32,
                    "GPU F16 chrono TemporalDetectEngine must preserve F32 recurrent memory across replays"
                );
            }
            assert!(
                gp_f16.plan_replays() >= 1,
                "expected GPU F16 plan replay on frame 3, refusal={:?}",
                gp_f16.plan_refusal()
            );
        }
    }

    // MemoryWriteGate must reject oversized c_mid that would overflow c_mid * c_mid on wasm32.
    assert!(folo_omni::MemoryWriteGate::new(65_536, 8, &mut Rng::seed(1)).is_err());

    // 3. 300-frame full-occlusion sequence: visible frames 0..4, occluded 4..304, reappears at 304.
    let vis_img = make_target_frame(12, 12, 4);
    let occ_img = make_blank_frame();
    let occ_model = FoloOmniModel::new(cfg, &mut Rng::seed(955)).unwrap();
    calibrate_visible_vs_occluded_head(&occ_model, &vis_img, &occ_img);
    occ_model.eval();

    let mut eng = TemporalDetectEngine::new(occ_model, nms, 0.0)
        .unwrap()
        .with_emit_anticipated(false)
        .with_predictive_fusion(false)
        .with_persistence(
            TemporalPersistenceConfig::default().with_max_occluded_frames(300).with_feedback_fused_neck(true),
        )
        .unwrap();

    // Frames 0..4: visible object establishes persistent slot_id.
    let out0 = eng.reset(&vis_img, 42).unwrap();
    assert!(!out0.detections.is_empty(), "frame 0 must detect visible target");
    assert_eq!(out0.persistent_objects.len(), out0.detections.len());
    let tracked_id = out0.persistent_objects[0].slot_id;
    assert!(out0.persistent_objects[0].visible);
    assert_eq!(out0.persistent_objects[0].occluded_frames, 0);

    for f in 1..4u64 {
        let out = eng.detect_next(&vis_img, None).unwrap();
        assert!(!out.detections.is_empty(), "frame {f} must detect visible target");
        let slot =
            out.persistent_objects.iter().find(|s| s.slot_id == tracked_id).expect("tracked slot active");
        assert!(slot.visible && slot.occluded_frames == 0 && slot.last_seen_frame == f);
    }

    // Frames 4..304 (300 consecutive fully occluded frames): detections empty, slot survives & coasts!
    for occ_step in 1..=300u64 {
        let out = eng.detect_next(&occ_img, None).unwrap();
        assert!(out.detections.is_empty(), "occluded frame {} unexpectedly had detections", out.frame_index);
        let slot = out
            .persistent_objects
            .iter()
            .find(|s| s.slot_id == tracked_id)
            .unwrap_or_else(|| panic!("slot {tracked_id} lost at occluded step {occ_step}"));
        assert!(!slot.visible);
        assert_eq!(slot.occluded_frames, occ_step);
        assert_eq!(slot.last_seen_frame, 3);
    }

    // Frame 304: object reappears -> exact same `slot_id` is re-identified cleanly!
    let out_reappear = eng.detect_next(&vis_img, None).unwrap();
    assert_eq!(out_reappear.frame_index, 304);
    assert!(!out_reappear.detections.is_empty(), "frame 304 must detect reappearing target");
    let reid_slot = out_reappear
        .persistent_objects
        .iter()
        .find(|s| s.slot_id == tracked_id)
        .expect("reappearing target must preserve original slot_id");
    assert!(reid_slot.visible);
    assert_eq!(reid_slot.occluded_frames, 0);
    assert_eq!(reid_slot.last_seen_frame, 304);

    // Verify eviction after exceeding max_occluded_frames.
    for _ in 0..300 {
        let out = eng.detect_next(&occ_img, None).unwrap();
        assert!(out.persistent_objects.iter().any(|s| s.slot_id == tracked_id));
    }
    let out_expired = eng.detect_next(&occ_img, None).unwrap();
    assert!(
        !out_expired.persistent_objects.iter().any(|s| s.slot_id == tracked_id),
        "slot must expire on occluded frame 301 (> max_occluded_frames=300)"
    );
}
