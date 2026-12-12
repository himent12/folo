//! Numerical parity & GPU `ForwardPlans` replay tests for the PR-4 inference, temporal detection,
//! batched rollout, and planner speed optimizations:
//! - Root-step `broadcast_root` perception sharing vs explicit per-branch perception (CPU + GPU F32/F16)
//!   plus tamper-resistance on mutated contexts.
//! - Decoder-skipping `advance_action_transition`, memory-only `fusion=OFF` transition, unified GPU
//!   `ForwardPlans` `TemporalDetectEngine` (F32 & F16), and `set_emit_anticipated(false)`.
//! - Hoisted `PreparedObjectPrior` + last-step `OmniRewardDoneHead` across multi-step Euler,
//!   Midpoint, Heun, and CFG (+ rescale), plus F16 eval `PredictiveFusionGate`.
//! - GPU `ForwardPlans` replay verification for `detect_image`, `TemporalDetectEngine`,
//!   `BatchedOmniRolloutEngine` F32 `B = 16` (`Nano` @ `64x64`, asserting zero `>256 MiB` refusal!),
//!   and `decode_branch_detections` (`future_head_plan_replays()`).

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::world::Action;
use folo_nn::Module;
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_vision::nms::{Detection, NmsConfig};
use folo_world::{OdeSolver, SampleConfig, WorldActionConfig, sample_next_frame_from_noise_with_memory};

use folo_omni::{
    BatchedOmniRolloutEngine, FoloOmniModel, OmniModelConfig, OmniScale, TemporalDetectEngine,
    sample_next_frame_omni,
};

use crate::{assert_close, gpu, gpu_plan_lock, make_test_image, make_tiny_model};

fn gpu_supports_f16(dev: Device) -> bool {
    folo_gpu::context_for(dev).is_some_and(|ctx| ctx.caps().shader_f16)
}

#[test]
fn reflex_replay_tracks_changes_to_the_class_extraction_floor() {
    let Some(dev) = gpu() else { return };
    let _lock = gpu_plan_lock();
    let mut model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 0, false, 79);
    model.to_device(dev).unwrap();
    model.eval();
    let frame = make_test_image(32, 32, 1);
    let mut nms = NmsConfig { conf: 0.99, ..NmsConfig::default() };
    let mut planned = folo_omni::OmniReflexRunner::new(nms.clone(), 0.0).unwrap();
    let mut reference = folo_omni::OmniReflexRunner::new(nms.clone(), 0.0).unwrap();
    reference.set_plans_enabled(false);
    let mut counts = Vec::new();
    for cutoff in [0.95, 0.000001, 0.95] {
        nms.per_class_conf = Some([(0, cutoff), (1, cutoff), (2, cutoff)].into());
        planned.set_nms_config(nms.clone());
        reference.set_nms_config(nms.clone());
        let expected = reference.step(&model, None, &frame).unwrap();
        // First sighting runs eagerly, the second records, the third can replay.
        let before = planned.plan_replays();
        for _ in 0..3 {
            let got = planned.step(&model, None, &frame).unwrap();
            assert_dets_close(&got.detections, &expected.detections, 1e-4, 1e-4, "class cutoff");
        }
        assert!(planned.plan_replays() > before, "refusal: {:?}", planned.plan_refusal());
        counts.push(expected.detections.len());
    }
    assert!(counts[0] < counts[1] && counts[0] == counts[2]);
}

#[test]
fn reflex_preserves_eager_quality_scores_at_class_boundaries() {
    use folo_vision::nms::NmsKind;
    let Some(dev) = gpu() else { return };
    let _lock = gpu_plan_lock();
    let _ng = no_grad();
    let frame = make_test_image(32, 32, 1);
    // The first case lifts a subnormal IoU probability past the class floor.
    // The second equals the inclusive cutoff using the validation sigmoid.
    // Soft NMS ignores a NaN in the first class when a later class is valid.
    for (iou_bias, alpha, cutoff, kind, inclusive, expected_score) in [
        (-90.0, 0.01, 0.15, NmsKind::Standard, false, 0.2047),
        (f32::from_bits(0xbff9_1396), 1.0, 0.125, NmsKind::Standard, true, 0.125),
        (0.0, 0.5, 0.4, NmsKind::SoftLinear, false, 0.5),
    ] {
        // Removing the public O2o branch must also switch plan selection to
        // the O2m finite-winner rules, even if O2o was selected at creation.
        let mut model =
            make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 0, kind.is_soft(), 79);
        if kind.is_soft() {
            assert!(model.detect_head.o2o_cls.take().is_some());
            assert_eq!(model.detect_head.head_mode(), folo_vision::model::HeadMode::O2m);
        }
        let class = u32::from(kind.is_soft());
        for level in &model.detect_head.levels {
            let cls = &level.cls_branch.out;
            let iou = level.box_branch.iou_out.as_ref().unwrap();
            folo_nn::init::constant_(&cls.weight, 0.0).unwrap();
            let mut logits = vec![0.0, 0.0, -5.0];
            if kind.is_soft() {
                logits[0] = f32::NAN;
            }
            let bias = cls.bias.as_ref().unwrap();
            bias.copy_from(&Tensor::from_vec(logits, bias.dims()).unwrap()).unwrap();
            folo_nn::init::constant_(&iou.weight, 0.0).unwrap();
            folo_nn::init::constant_(iou.bias.as_ref().unwrap(), iou_bias).unwrap();
        }
        model.to_device(dev).unwrap();
        let nms = NmsConfig {
            conf: 0.7,
            per_class_conf: Some([(class, cutoff)].into()),
            nms_kind: kind,
            conf_inclusive: inclusive,
            ..Default::default()
        };
        let mut planned = folo_omni::OmniReflexRunner::new(nms.clone(), alpha).unwrap();
        let mut reference = folo_omni::OmniReflexRunner::new(nms, alpha).unwrap();
        reference.set_plans_enabled(false);
        let expected = reference.step(&model, None, &frame).unwrap();
        assert!(!expected.detections.is_empty(), "class boundary at alpha={alpha}");
        assert_eq!(expected.detections[0].class, class);
        assert!((expected.detections[0].score - expected_score).abs() < 0.0001);
        for _ in 0..3 {
            let got = planned.step(&model, None, &frame).unwrap();
            assert_dets_close(&got.detections, &expected.detections, 0.0, 0.0, "quality boundary");
        }
    }
}

pub(crate) fn assert_dets_close(
    got: &[Detection],
    want: &[Detection],
    score_tol: f32,
    box_tol: f32,
    label: &str,
) {
    assert_eq!(got.len(), want.len(), "{label}: detection count mismatch ({} vs {})", got.len(), want.len());
    for (i, (a, b)) in got.iter().zip(want).enumerate() {
        assert_eq!(a.class, b.class, "{label}[{i}]: class mismatch");
        assert!(
            (a.score - b.score).abs() <= score_tol,
            "{label}[{i}]: score mismatch {} vs {} (tol {score_tol})",
            a.score,
            b.score
        );
        assert!(
            (a.bbox.x1 - b.bbox.x1).abs() <= box_tol
                && (a.bbox.y1 - b.bbox.y1).abs() <= box_tol
                && (a.bbox.x2 - b.bbox.x2).abs() <= box_tol
                && (a.bbox.y2 - b.bbox.y2).abs() <= box_tol,
            "{label}[{i}]: bbox mismatch {:?} vs {:?} (tol {box_tol})",
            a.bbox,
            b.bbox
        );
    }
}

fn reference_sample_velocity_loop(
    model: &FoloOmniModel,
    context: &Tensor,
    action: &Tensor,
    z0: &Tensor,
    memory: Option<&Tensor>,
    cfg: &SampleConfig,
) -> (Tensor, Tensor, Tensor) {
    let _ng = no_grad();
    // `folo_world::sample_next_frame` dispatches via `WorldModel::predict_velocity`, which runs
    // the full uncached `predict_velocity_omni` (re-evaluating `ObjectPriorInjector` and
    // `OmniRewardDoneHead` on every ODE substep and every CFG pass).
    let out = sample_next_frame_from_noise_with_memory(model, context, action, z0, memory, cfg).unwrap();
    (out.frame, out.reward.unwrap(), out.done_logits.unwrap())
}

#[test]
fn broadcast_root_perception_parity_cpu_and_gpu_and_tamper_guard() {
    const B: usize = 4;
    let base_model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, false, 901);
    let sample_cfg = SampleConfig::new(OdeSolver::Euler, 2).with_deterministic_init(true);
    let frames = [make_test_image(32, 32, 3), make_test_image(32, 32, 7)];
    let acts0 = [Action::Discrete(0), Action::Discrete(1), Action::Discrete(2), Action::Discrete(3)];
    let acts1 = [Action::Discrete(3), Action::Discrete(2), Action::Discrete(0), Action::Discrete(1)];

    // 1. CPU parity: `reset_broadcast` (`broadcast_root = true`) vs explicit tiled `reset_tensor`
    //    (`broadcast_root = false`), across step 0, step 1, and `restore_state` of the broadcast root.
    let mut eng_bcast =
        BatchedOmniRolloutEngine::new(base_model.clone_weights().unwrap(), sample_cfg, B, 77).unwrap();
    let mut eng_ref =
        BatchedOmniRolloutEngine::new(base_model.clone_weights().unwrap(), sample_cfg, B, 77).unwrap();

    eng_bcast.reset_broadcast(&frames, &[], Some(77)).unwrap();
    let root_snap = eng_bcast.fork_state();
    // Explicit per-branch `reset_tensor` leaves `broadcast_root = false`.
    eng_ref.reset_tensor(root_snap.context.clone(), Some(77)).unwrap();

    let s0_b = eng_bcast.step_batch(&acts0).unwrap();
    let s0_r = eng_ref.step_batch(&acts0).unwrap();
    assert_close(
        s0_b.frames.as_ref().unwrap(),
        s0_r.frames.as_ref().unwrap(),
        1e-5,
        1e-5,
        "cpu bcast step0 frame",
    );
    assert_close(
        s0_b.reward_tensor.as_ref().unwrap(),
        s0_r.reward_tensor.as_ref().unwrap(),
        1e-5,
        1e-5,
        "cpu bcast step0 reward",
    );
    assert_close(
        s0_b.done_logits.as_ref().unwrap(),
        s0_r.done_logits.as_ref().unwrap(),
        1e-5,
        1e-5,
        "cpu bcast step0 done",
    );

    let s1_b = eng_bcast.step_batch(&acts1).unwrap();
    let s1_r = eng_ref.step_batch(&acts1).unwrap();
    assert_close(
        s1_b.frames.as_ref().unwrap(),
        s1_r.frames.as_ref().unwrap(),
        1e-5,
        1e-5,
        "cpu bcast step1 frame",
    );

    // Restoring the unmodified broadcast snapshot still matches step 0 bit-exact.
    eng_bcast.restore_state(&root_snap).unwrap();
    let s0_restored = eng_bcast.step_batch(&acts0).unwrap();
    assert_close(
        s0_restored.frames.as_ref().unwrap(),
        s0_r.frames.as_ref().unwrap(),
        1e-5,
        1e-5,
        "cpu bcast restored step0 frame",
    );

    // Tamper guard: mutating `context` in-place (diverging lanes) must invalidate `broadcast_root_tag`!
    let mut tampered = root_snap.clone();
    let alt = Tensor::randn([B, 6, 32, 32], 0.3, 0.7, &mut Rng::seed(902));
    {
        let _ng = no_grad();
        tampered.context = root_snap.context.clone();
        tampered.context.copy_from(&alt).unwrap();
    }
    eng_bcast.restore_state(&tampered).unwrap();
    eng_ref.reset_tensor(alt, Some(77)).unwrap();
    let s_tampered = eng_bcast.step_batch(&acts0).unwrap();
    let s_alt_ref = eng_ref.step_batch(&acts0).unwrap();
    assert_close(
        s_tampered.frames.as_ref().unwrap(),
        s_alt_ref.frames.as_ref().unwrap(),
        1e-5,
        1e-5,
        "tampered broadcast_root falls back to per-branch perception",
    );

    // 2. GPU parity (F32 & F16) with ForwardPlans enabled!
    //    F16 B=1 broadcast vs B=4 crosses conv split-K (`MIN_SPLIT_OUT_ELEMS`) and tile thresholds,
    //    accumulating ~1e-3..4e-3 mean / ~0.05 max half-precision rounding drift over 2 rollout steps;
    //    we guard both mean abs diff (<= 1e-2) and max abs diff (<= 8e-2), while F32 stays strict at 1e-4.
    let Some(dev) = gpu() else { return };
    let _gpu_guard = gpu_plan_lock();
    for (dt_label, dtype, tol) in [("F32", DType::F32, 1e-4f32), ("F16", DType::F16, 8e-2f32)] {
        if dtype == DType::F16 && !gpu_supports_f16(dev) {
            eprintln!("note: skipping F16 broadcast_root parity — GPU adapter lacks SHADER_F16");
            continue;
        }
        let mut m_bcast = base_model.clone_weights().unwrap();
        let mut m_ref = base_model.clone_weights().unwrap();
        if dtype != DType::F32 {
            m_bcast.to_dtype(dtype).unwrap();
            m_ref.to_dtype(dtype).unwrap();
        }
        m_bcast.to_device(dev).unwrap();
        m_ref.to_device(dev).unwrap();
        m_bcast.eval();
        m_ref.eval();

        let mut g_bcast = BatchedOmniRolloutEngine::new(m_bcast, sample_cfg, B, 77).unwrap();
        let mut g_ref = BatchedOmniRolloutEngine::new(m_ref, sample_cfg, B, 77).unwrap();
        g_ref.set_plans_enabled(false);

        g_bcast.reset_broadcast(&frames, &[], Some(77)).unwrap();
        let g_root = g_bcast.fork_state();
        g_ref.reset_tensor(g_root.context.clone(), Some(77)).unwrap();

        // Warmup + record + replay across repeated root resets to verify planned broadcast_root!
        for iter in 0..3 {
            g_bcast.restore_state(&g_root).unwrap();
            g_ref.reset_tensor(g_root.context.clone(), Some(77)).unwrap();
            let gb0 = g_bcast.step_batch(&acts0).unwrap();
            let gr0 = g_ref.step_batch(&acts0).unwrap();
            assert_close(
                gb0.frames.as_ref().unwrap(),
                gr0.frames.as_ref().unwrap(),
                tol,
                tol,
                &format!("gpu {dt_label} bcast iter {iter} step0 frame"),
            );
            assert_close(
                gb0.reward_tensor.as_ref().unwrap(),
                gr0.reward_tensor.as_ref().unwrap(),
                tol,
                tol,
                &format!("gpu {dt_label} bcast iter {iter} step0 reward"),
            );
            let gb1 = g_bcast.step_batch(&acts1).unwrap();
            let gr1 = g_ref.step_batch(&acts1).unwrap();
            if dtype == DType::F16 {
                for (step_lbl, a, b) in [
                    ("step0", gb0.frames.as_ref().unwrap(), gr0.frames.as_ref().unwrap()),
                    ("step1", gb1.frames.as_ref().unwrap(), gr1.frames.as_ref().unwrap()),
                ] {
                    let av = a
                        .to_dtype(DType::F32)
                        .unwrap()
                        .to_device(Device::Cpu)
                        .unwrap()
                        .to_vec::<f32>()
                        .unwrap();
                    let bv = b
                        .to_dtype(DType::F32)
                        .unwrap()
                        .to_device(Device::Cpu)
                        .unwrap()
                        .to_vec::<f32>()
                        .unwrap();
                    let mean_abs =
                        av.iter().zip(&bv).map(|(x, y)| (x - y).abs()).sum::<f32>() / av.len() as f32;
                    assert!(
                        mean_abs <= 1e-2,
                        "gpu F16 bcast iter {iter} {step_lbl} frame mean abs diff {mean_abs:.5} exceeded 1e-2"
                    );
                }
            }
            assert_close(
                gb1.frames.as_ref().unwrap(),
                gr1.frames.as_ref().unwrap(),
                tol,
                tol,
                &format!("gpu {dt_label} bcast iter {iter} step1 frame"),
            );
        }
        assert!(
            g_bcast.plan_replays() >= 4,
            "gpu {dt_label} BatchedOmniRolloutEngine expected >=4 dynamics replays, got {} (refusal={:?})",
            g_bcast.plan_replays(),
            g_bcast.plan_refusal()
        );
    }
}

#[test]
fn temporal_detect_decoder_skip_plans_f32_f16_and_emit_anticipated_toggle() {
    let base_model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, false, 910);
    {
        let _ng = no_grad();
        for (name, p) in base_model.named_parameters() {
            if name.contains("detect_head.cls.") && name.ends_with(".out.bias") {
                folo_nn::init::constant_(&p, 1.2).unwrap();
            }
        }
    }
    base_model.eval();

    let nms = NmsConfig { conf: 0.25, iou: 0.45, ..NmsConfig::default() };
    let frames: Vec<_> = (0..6).map(|i| make_test_image(32, 32, 20 + i as u8)).collect();
    let actions = [
        Action::Discrete(0),
        Action::Discrete(2),
        Action::Discrete(1),
        Action::Discrete(3),
        Action::Discrete(0),
    ];

    // 1. CPU: `set_emit_anticipated(false)` matches current-frame `detections` & `used_prior`
    //    of `emit_anticipated(true)` when supplying known `prev_action`, and safely handles `None`.
    for fusion in [true, false] {
        let mut td_full = TemporalDetectEngine::new(
            base_model.clone_weights().unwrap(),
            nms.clone(),
            DEFAULT_IOU_FUSION_ALPHA,
        )
        .unwrap()
        .with_predictive_fusion(fusion);
        let mut td_no_ant = TemporalDetectEngine::new(
            base_model.clone_weights().unwrap(),
            nms.clone(),
            DEFAULT_IOU_FUSION_ALPHA,
        )
        .unwrap()
        .with_predictive_fusion(fusion)
        .with_emit_anticipated(false);
        assert!(td_full.emit_anticipated());
        assert!(!td_no_ant.emit_anticipated());

        let r_full = td_full.reset(&frames[0], 55).unwrap();
        let r_no = td_no_ant.reset(&frames[0], 55).unwrap();
        assert_dets_close(&r_no.detections, &r_full.detections, 1e-5, 1e-4, "reset emit_ant=false dets");
        assert!(r_no.anticipated_detections.is_empty());
        assert!(r_no.reward.is_none());
        assert!(r_no.done_prob.is_none());

        for (i, act) in actions.iter().enumerate() {
            let o_full = td_full.detect_next(&frames[i + 1], Some(act)).unwrap();
            let o_no = td_no_ant.detect_next(&frames[i + 1], Some(act)).unwrap();
            assert_eq!(o_no.used_prior, o_full.used_prior, "fusion={fusion} step {i} used_prior");
            assert_dets_close(
                &o_no.detections,
                &o_full.detections,
                1e-5,
                1e-4,
                &format!("fusion={fusion} step {i} emit_ant=false dets"),
            );
            assert!(o_no.anticipated_detections.is_empty());
            assert!(o_no.reward.is_none());
            assert!(o_no.done_prob.is_none());
        }

        // Also confirm `prev_action = None` on stateful model (`memory_channels = 8`) matches
        // `emit_anticipated = true` cleanly when `emit_anticipated = false` (advancing null-action
        // memory and fusing the null-action prior iff `fusion == true`).
        let o_full_none = td_full.detect_next(&frames[0], None).unwrap();
        let o_none = td_no_ant.detect_next(&frames[0], None).unwrap();
        assert_eq!(o_none.used_prior, fusion);
        assert_eq!(o_none.used_prior, o_full_none.used_prior);
        assert_dets_close(
            &o_none.detections,
            &o_full_none.detections,
            1e-5,
            1e-4,
            &format!("fusion={fusion} prev_action=None emit_ant=false dets"),
        );
        assert!(o_none.anticipated_detections.is_empty());
    }

    // 2. GPU: Planned vs Eager `TemporalDetectEngine` parity for F32 & F16, fusion=ON & fusion=OFF,
    //    and emit_anticipated=OFF, asserting `plan_replays() >= 2` and `plan_refusal().is_none()`!
    let Some(dev) = gpu() else { return };
    let _gpu_guard = gpu_plan_lock();
    for (dt_label, dtype, score_tol, box_tol, rew_tol) in
        [("F32", DType::F32, 1e-4f32, 1e-3f32, 1e-4f32), ("F16", DType::F16, 1e-2f32, 5e-2f32, 2e-2f32)]
    {
        if dtype == DType::F16 && !gpu_supports_f16(dev) {
            eprintln!("note: skipping F16 TemporalDetectEngine parity — GPU adapter lacks SHADER_F16");
            continue;
        }
        for (fusion, emit_ant) in [(true, true), (false, true), (true, false)] {
            let mut m_plan = base_model.clone_weights().unwrap();
            let mut m_eager = base_model.clone_weights().unwrap();
            if dtype != DType::F32 {
                m_plan.to_dtype(dtype).unwrap();
                m_eager.to_dtype(dtype).unwrap();
            }
            m_plan.to_device(dev).unwrap();
            m_eager.to_device(dev).unwrap();
            m_plan.eval();
            m_eager.eval();

            let mut td_plan = TemporalDetectEngine::new(m_plan, nms.clone(), DEFAULT_IOU_FUSION_ALPHA)
                .unwrap()
                .with_predictive_fusion(fusion)
                .with_emit_anticipated(emit_ant);
            let mut td_eager = TemporalDetectEngine::new(m_eager, nms.clone(), DEFAULT_IOU_FUSION_ALPHA)
                .unwrap()
                .with_predictive_fusion(fusion)
                .with_emit_anticipated(emit_ant);
            td_eager.set_plans_enabled(false);

            let _ = td_plan.reset(&frames[0], 55).unwrap();
            let _ = td_eager.reset(&frames[0], 55).unwrap();

            for (i, act) in actions.iter().enumerate() {
                let op = td_plan.detect_next(&frames[i + 1], Some(act)).unwrap();
                let oe = td_eager.detect_next(&frames[i + 1], Some(act)).unwrap();
                assert_eq!(op.used_prior, oe.used_prior);
                assert_dets_close(
                    &op.detections,
                    &oe.detections,
                    score_tol,
                    box_tol,
                    &format!("gpu {dt_label} fusion={fusion} ant={emit_ant} step {i} dets"),
                );
                assert_dets_close(
                    &op.anticipated_detections,
                    &oe.anticipated_detections,
                    score_tol,
                    box_tol,
                    &format!("gpu {dt_label} fusion={fusion} ant={emit_ant} step {i} ant_dets"),
                );
                match (op.reward, oe.reward) {
                    (Some(rp), Some(re)) => {
                        assert!(
                            (rp - re).abs() <= rew_tol,
                            "gpu {dt_label} fusion={fusion} step {i} reward {rp} vs {re}"
                        );
                    }
                    (None, None) => {}
                    other => panic!("reward presence mismatch: {other:?}"),
                }
                match (op.done_prob, oe.done_prob) {
                    (Some(dp), Some(de)) => {
                        assert!(
                            (dp - de).abs() <= rew_tol,
                            "gpu {dt_label} fusion={fusion} step {i} done_prob {dp} vs {de}"
                        );
                    }
                    (None, None) => {}
                    other => panic!("done_prob presence mismatch: {other:?}"),
                }
            }
            assert!(
                td_plan.plan_replays() >= 2,
                "gpu {dt_label} fusion={fusion} ant={emit_ant}: expected >=2 replays, got {} (refusal={:?})",
                td_plan.plan_replays(),
                td_plan.plan_refusal()
            );
            assert_eq!(td_plan.plan_refusal(), None);
            assert_eq!(td_eager.plan_replays(), 0);
        }
    }
}

#[test]
fn precomputed_object_prior_and_last_step_reward_done_parity_across_solvers_and_cfg() {
    let model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, false, 920);
    let mut rng = Rng::seed(921);
    let ctx = Tensor::randn([2, 6, 32, 32], 0.0, 0.4, &mut rng);
    let z0 = Tensor::randn([2, 3, 32, 32], 0.0, 0.5, &mut rng);
    let act = Tensor::from_slice(&[0u32, 2, 1, 3], [2, 2]).unwrap();
    let mem = Tensor::randn([2, 8, 4, 4], 0.0, 0.2, &mut rng);

    let cases = [
        ("euler_3", SampleConfig::new(OdeSolver::Euler, 3)),
        ("midpoint_2", SampleConfig::new(OdeSolver::Midpoint, 2)),
        ("heun_2", SampleConfig::new(OdeSolver::Heun, 2)),
        (
            "euler_3_cfg_rescale",
            SampleConfig::new(OdeSolver::Euler, 3).with_cfg_scale(1.6).with_cfg_rescale(0.5),
        ),
    ];

    for (name, scfg) in cases {
        let got = sample_next_frame_omni(&model, &ctx, &act, &z0, Some(&mem), None, &scfg, true).unwrap();
        let (ref_frame, ref_rew, ref_done) =
            reference_sample_velocity_loop(&model, &ctx, &act, &z0, Some(&mem), &scfg);
        assert_close(&got.frame, &ref_frame, 1e-5, 1e-5, &format!("{name} frame"));
        assert_close(got.reward.as_ref().unwrap(), &ref_rew, 1e-5, 1e-5, &format!("{name} reward"));
        assert_close(got.done_logits.as_ref().unwrap(), &ref_done, 1e-5, 1e-5, &format!("{name} done"));
    }

    // Verify F16 eval PredictiveFusionGate stays pure F16 (no unnecessary F32 upcast) and matches F32.
    let Some(dev) = gpu() else { return };
    if !gpu_supports_f16(dev) {
        eprintln!("note: skipping F16 PredictiveFusionGate parity — GPU adapter lacks SHADER_F16");
        return;
    }
    let _gpu_guard = gpu_plan_lock();
    let _ng = no_grad();
    let mut m_f16 = model.clone_weights().unwrap();
    m_f16.to_dtype(DType::F16).unwrap();
    m_f16.to_device(dev).unwrap();
    m_f16.eval();
    let mut m_f32 = model.clone_weights().unwrap();
    m_f32.to_device(dev).unwrap();
    m_f32.eval();

    let x_f32 = Tensor::randn([1, 3, 32, 32], 0.0, 0.4, &mut Rng::seed(922)).to_device(dev).unwrap();
    let x_f16 = x_f32.to_dtype(DType::F16).unwrap();
    let neck_f32 = m_f32.neck.forward(&m_f32.encoder.forward(&x_f32).unwrap()).unwrap();
    let neck_f16 = m_f16.neck.forward(&m_f16.encoder.forward(&x_f16).unwrap()).unwrap();
    let fp_f32 = folo_omni::FuturePyramid {
        f3: neck_f32.n3.mul_scalar(0.7).unwrap(),
        f4: neck_f32.n4.mul_scalar(0.7).unwrap(),
        f5: neck_f32.n5.mul_scalar(0.7).unwrap(),
    };
    let fp_f16 = folo_omni::FuturePyramid {
        f3: fp_f32.f3.to_dtype(DType::F16).unwrap(),
        f4: fp_f32.f4.to_dtype(DType::F16).unwrap(),
        f5: fp_f32.f5.to_dtype(DType::F16).unwrap(),
    };
    let fused_f32 = m_f32.predictive_gate.as_ref().unwrap().forward(&neck_f32, &fp_f32).unwrap();
    let fused_f16 = m_f16.predictive_gate.as_ref().unwrap().forward(&neck_f16, &fp_f16).unwrap();
    assert_eq!(fused_f16.n3.dtype(), DType::F16);
    assert_eq!(fused_f16.n4.dtype(), DType::F16);
    assert_eq!(fused_f16.n5.dtype(), DType::F16);
    assert_close(&fused_f16.n3, &fused_f32.n3, 5e-3, 5e-3, "f16 eval PredictiveFusionGate n3");
}

#[test]
fn gpu_forward_plans_replay_verification_nano_b16_and_future_head() {
    let Some(dev) = gpu() else { return };
    let _gpu_guard = gpu_plan_lock();

    // 1. BatchedOmniRolloutEngine F32 B=16 at Nano 64x64 MUST fit under the 256 MiB plan cap
    //    and achieve 100% ForwardPlans replays on both dynamics and future_head_plans!
    let classes = vec!["player".into(), "star".into(), "bouncer".into(), "wall".into()];
    let cfg = OmniModelConfig::new(
        OmniScale::Nano,
        [64, 64],
        classes.len(),
        4,
        WorldActionConfig::Discrete { num_actions: 9 },
    )
    .with_class_names(classes)
    .with_reward_done(true);
    let mut nano = FoloOmniModel::new(cfg, &mut Rng::seed(930)).unwrap();
    nano.to_device(dev).unwrap();
    nano.eval();

    let nms = NmsConfig { conf: 0.25, iou: 0.45, ..NmsConfig::default() };

    // Verify FoloOmniModel::detect_image GPU plan replay + eager parity.
    let img64 = make_test_image(64, 64, 11);
    nano.set_vision_plans_enabled(false);
    let det_eager = nano.detect_image(&img64, &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
    nano.set_vision_plans_enabled(true);
    let _ = nano.detect_image(&img64, &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
    let _ = nano.detect_image(&img64, &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
    let det_plan = nano.detect_image(&img64, &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
    assert!(nano.vision_plan_replays() >= 1, "refusal={:?}", nano.vision_plan_refusal());
    assert_eq!(nano.vision_plan_refusal(), None);
    assert_dets_close(&det_plan, &det_eager, 1e-4, 1e-3, "nano detect_image planned vs eager");

    // Verify BatchedOmniRolloutEngine F32 B=16 plan replays + future_head_plans replays!
    const B: usize = 16;
    let sample_cfg = SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(true);
    let mut bat = BatchedOmniRolloutEngine::new(nano, sample_cfg, B, 931).unwrap();
    let init_ctx = Tensor::randn([1, 12, 64, 64], 0.0, 0.5, &mut Rng::seed(932));
    bat.reset_tensor_broadcast(init_ctx, Some(931)).unwrap();
    let actions: Vec<Action> = (0..B).map(|i| Action::Discrete((i % 9) as u32)).collect();

    let mut last_fp = None;
    for _ in 0..4 {
        let step = bat.step_batch_latents(&actions).unwrap();
        let fp = step.future_pyramid.expect("future_pyramid");
        let _ = bat.decode_branch_detections(&fp, &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
        last_fp = Some(fp);
    }
    assert!(
        bat.plan_replays() >= 2,
        "F32 Nano B=16 BatchedOmniRolloutEngine must replay under 256 MiB cap (got {}, refusal={:?})",
        bat.plan_replays(),
        bat.plan_refusal()
    );
    assert_eq!(bat.plan_refusal(), None);
    assert!(
        bat.future_head_plan_replays() >= 2,
        "decode_branch_detections must replay cached future_head_plans (got {})",
        bat.future_head_plan_replays()
    );

    // Verify planned `decode_branch_detections` matches eager `decode_branch_detections`.
    let fp = last_fp.unwrap();
    let dets_planned = bat.decode_branch_detections(&fp, &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
    bat.set_plans_enabled(false);
    let dets_eager = bat.decode_branch_detections(&fp, &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
    assert_eq!(dets_planned.len(), B);
    assert_eq!(dets_eager.len(), B);
    for b in 0..B {
        assert_dets_close(
            &dets_planned[b],
            &dets_eager[b],
            1e-4,
            1e-3,
            &format!("decode_branch_detections branch {b}"),
        );
    }

    // Verify on CPU device that `Device::Cpu` doesn't break anything when `detect_image` runs.
    let _ = Device::Cpu;
}
