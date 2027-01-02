//! Shared engine/planner test pairs and parity harnesses for `folo-omni` integration tests.

use folo_api::OmniPlanObjective;
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::Image;
use folo_data::world::{Action, ActionSpace};
use folo_omni::{
    BatchedOmniRolloutEngine, FoloOmniModel, OmniModel, OmniPerceptionContext, OmniPlanner,
    OmniPlannerConfig, OmniReflexRunner, OmniRolloutEngine, OmniVelocityOutput, TemporalDetectEngine,
};
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_vision::nms::NmsConfig;
use folo_world::{PlannerConfig, SampleConfig};

use super::{assert_all_finite, assert_dets_close, clone_eval_on, gpu, gpu_plan_lock, sample_euler};

pub fn rollout_eng<M: OmniModel>(model: M, steps: usize, det: bool, seed: u64) -> OmniRolloutEngine<M> {
    OmniRolloutEngine::new(model, sample_euler(steps, det), seed).unwrap()
}

pub fn rollout_reset<M: OmniModel>(
    model: M,
    frames: &[Image],
    steps: usize,
    det: bool,
    seed: u64,
) -> OmniRolloutEngine<M> {
    let mut eng = rollout_eng(model, steps, det, seed);
    eng.reset_frames(frames, Some(seed)).unwrap();
    eng
}

pub fn batched_eng<M: OmniModel>(
    model: M,
    batch: usize,
    steps: usize,
    det: bool,
    seed: u64,
) -> BatchedOmniRolloutEngine<M> {
    BatchedOmniRolloutEngine::new(model, sample_euler(steps, det), batch, seed).unwrap()
}

pub fn td_eng<M: OmniModel>(model: M, nms: &NmsConfig, alpha: f32) -> TemporalDetectEngine<M> {
    TemporalDetectEngine::new(model, nms.clone(), alpha).unwrap()
}

/// Construct a `TemporalDetectEngine` with [`DEFAULT_IOU_FUSION_ALPHA`].
pub fn td_default<M: OmniModel>(model: M, nms: &NmsConfig) -> TemporalDetectEngine<M> {
    td_eng(model, nms, DEFAULT_IOU_FUSION_ALPHA)
}

/// Construct a `TemporalDetectEngine` with a custom `SampleConfig` and [`DEFAULT_IOU_FUSION_ALPHA`].
pub fn td_with_sample<M: OmniModel>(model: M, sc: SampleConfig, nms: &NmsConfig) -> TemporalDetectEngine<M> {
    TemporalDetectEngine::with_sample_config(model, sc, nms.clone(), DEFAULT_IOU_FUSION_ALPHA).unwrap()
}

pub fn planner_eng<M: OmniModel>(
    model: M,
    batch: usize,
    steps: usize,
    det: bool,
    seed: u64,
    space: ActionSpace,
    cfg: OmniPlannerConfig,
) -> OmniPlanner<M> {
    OmniPlanner::from_engine(batched_eng(model, batch, steps, det, seed), space, cfg).unwrap()
}

pub fn mk_planner<M: OmniModel>(
    model: M,
    steps: usize,
    det: bool,
    space: ActionSpace,
    cfg: OmniPlannerConfig,
) -> OmniPlanner<M> {
    OmniPlanner::new(model, sample_euler(steps, det), space, cfg).unwrap()
}

pub fn plan_cfg(planner: PlannerConfig, objectives: Vec<OmniPlanObjective>) -> OmniPlannerConfig {
    OmniPlannerConfig::new(planner, objectives)
}

#[allow(clippy::too_many_arguments)]
#[track_caller]
pub fn vel_step(
    m: &FoloOmniModel,
    x: &Tensor,
    ctx: &Tensor,
    t: &Tensor,
    tau: &Tensor,
    act: &Tensor,
    mem: Option<&Tensor>,
    pctx: Option<&OmniPerceptionContext>,
    fp: bool,
) -> OmniVelocityOutput {
    m.predict_velocity_omni(x, ctx, t, tau, act, mem, pctx, fp).unwrap()
}

fn planned_pair<T>(make: impl Fn() -> T, disable: impl Fn(&mut T)) -> (T, T) {
    let (p, mut e) = (make(), make());
    disable(&mut e);
    (p, e)
}

pub fn td_pair(
    base: &FoloOmniModel,
    dev: Device,
    dt: DType,
    scfg: Option<SampleConfig>,
    nms: &NmsConfig,
) -> (TemporalDetectEngine<FoloOmniModel>, TemporalDetectEngine<FoloOmniModel>) {
    planned_pair(
        || {
            let m = clone_eval_on(base, dev, dt);
            if let Some(sc) = scfg { td_with_sample(m, sc, nms) } else { td_default(m, nms) }
        },
        |e| e.set_plans_enabled(false),
    )
}

#[track_caller]
pub fn assert_td_pair_stream(
    planned: &mut TemporalDetectEngine<FoloOmniModel>,
    eager: &mut TemporalDetectEngine<FoloOmniModel>,
    frames: &[Image],
    seed: u64,
    num_actions: u32,
    (score_tol, box_tol): (f32, f32),
    tag: &str,
) -> folo_omni::TemporalDetectOutput {
    let (pr0, er0) = (planned.reset(&frames[0], seed).unwrap(), eager.reset(&frames[0], seed).unwrap());
    super::assert_temporal_dets(&pr0, &er0, score_tol, box_tol, &format!("{tag} reset"));
    for (i, frame) in frames.iter().enumerate().skip(1) {
        let act = Action::Discrete((i as u32) % num_actions);
        super::assert_temporal_dets(
            &planned.detect_next(frame, Some(&act)).unwrap(),
            &eager.detect_next(frame, Some(&act)).unwrap(),
            score_tol,
            box_tol,
            &format!("{tag} {i}"),
        );
    }
    assert!(planned.plan_replays() > 0 && planned.plan_refusal().is_none());
    pr0
}

pub fn rollout_pair(
    base: &FoloOmniModel,
    dev: Device,
    dt: DType,
    scfg: SampleConfig,
    seed: u64,
) -> (OmniRolloutEngine<FoloOmniModel>, OmniRolloutEngine<FoloOmniModel>) {
    planned_pair(
        || OmniRolloutEngine::new(clone_eval_on(base, dev, dt), scfg, seed).unwrap(),
        |e| e.set_plans_enabled(false),
    )
}

pub fn batched_pair(
    base: &FoloOmniModel,
    dev: Device,
    dt: DType,
    scfg: SampleConfig,
    batch: usize,
    seed: u64,
) -> (BatchedOmniRolloutEngine<FoloOmniModel>, BatchedOmniRolloutEngine<FoloOmniModel>) {
    planned_pair(
        || BatchedOmniRolloutEngine::new(clone_eval_on(base, dev, dt), scfg, batch, seed).unwrap(),
        |e| e.set_plans_enabled(false),
    )
}

pub fn reflex_pair(nms: &NmsConfig, alpha: f32) -> (OmniReflexRunner, OmniReflexRunner) {
    planned_pair(|| OmniReflexRunner::new(nms.clone(), alpha).unwrap(), |e| e.set_plans_enabled(false))
}

/// Shared CPU + GPU planned-vs-eager decode parity check for `dfl_margin > 0` models
/// (used by both 3-level `model.rs` and 4-level `p2_head.rs`).
#[track_caller]
pub fn assert_dfl_margin_decode_parity(
    model: &FoloOmniModel,
    imgs: &[Image],
    nms: &NmsConfig,
    alpha: f32,
    gpu_box_tol: f32,
    cpu_gpu_box_tol: f32,
    tag: &str,
) -> (Vec<folo_vision::nms::Detection>, Vec<folo_omni::TemporalDetectOutput>) {
    assert!(imgs.len() >= 4, "{tag}: expected at least 4 test images, got {}", imgs.len());
    let x0 = folo_world::image_to_neg_one_tensor(&imgs[0], Device::Cpu, DType::F32).unwrap();
    let eager_cpu = {
        let _ng = no_grad();
        model.forward_vision(&x0).unwrap().0.detections(nms, alpha).unwrap().pop().unwrap()
    };
    assert!(!eager_cpu.is_empty(), "{tag}: expected non-empty detections");
    assert_dets_close(
        &model.detect_image(&imgs[0], nms, alpha).unwrap(),
        &eager_cpu,
        1e-6,
        1e-6,
        &format!("{tag} cpu detect_image"),
    );

    let mut reflex_cpu = OmniReflexRunner::new(nms.clone(), alpha).unwrap();
    assert_dets_close(
        &reflex_cpu.step(model, None, &imgs[0]).unwrap().detections,
        &eager_cpu,
        1e-6,
        1e-6,
        &format!("{tag} cpu reflex"),
    );

    let mut td_cpu = TemporalDetectEngine::new(model.clone_weights().unwrap(), nms.clone(), alpha).unwrap();
    let t0 = td_cpu.reset(&imgs[0], 0).unwrap();
    assert_dets_close(&t0.detections, &eager_cpu, 1e-6, 1e-6, &format!("{tag} cpu td reset"));
    let cpu_steps: Vec<_> = (1..=3usize)
        .map(|i| {
            let out = td_cpu.detect_next(&imgs[i], Some(&Action::Discrete(i as u32))).unwrap();
            assert!(!out.anticipated_detections.is_empty(), "{tag} cpu td step {i} empty anticipated");
            out
        })
        .collect();

    if let Some(gpu_dev) = gpu() {
        let _guard = gpu_plan_lock();
        let m_gpu = clone_eval_on(model, gpu_dev, DType::F32);
        let _ = m_gpu.detect_image(&imgs[0], nms, alpha).unwrap();
        assert_dets_close(
            &m_gpu.detect_image(&imgs[0], nms, alpha).unwrap(),
            &eager_cpu,
            1e-4,
            gpu_box_tol,
            &format!("{tag} gpu detect_image planned"),
        );

        let mut reflex_gpu = OmniReflexRunner::new(nms.clone(), alpha).unwrap();
        let r: Vec<_> = (0..3).map(|_| reflex_gpu.step(&m_gpu, None, &imgs[0]).unwrap()).collect();
        assert!(
            r[1].used_plan || r[2].used_plan,
            "{tag}: reflex must replay GPU plan (refusal={:?})",
            reflex_gpu.plan_refusal()
        );
        for (i, ro) in r.iter().enumerate() {
            assert_dets_close(
                &ro.detections,
                &eager_cpu,
                1e-4,
                gpu_box_tol,
                &format!("{tag} gpu reflex {i}"),
            );
        }

        let (mut td_plan, mut td_eager) =
            (td_eng(m_gpu, nms, alpha), td_eng(clone_eval_on(model, gpu_dev, DType::F32), nms, alpha));
        td_eager.set_plans_enabled(false);
        let _ = (td_plan.reset(&imgs[0], 0).unwrap(), td_eager.reset(&imgs[0], 0).unwrap());
        for (step_idx, cpu_out) in cpu_steps.iter().enumerate() {
            let act = Action::Discrete((step_idx + 1) as u32);
            let eg = td_eager.detect_next(&imgs[step_idx + 1], Some(&act)).unwrap();
            let pl = td_plan.detect_next(&imgs[step_idx + 1], Some(&act)).unwrap();
            super::assert_temporal_dets(&pl, &eg, 1e-4, gpu_box_tol, &format!("{tag} gpu[{step_idx}]"));
            super::assert_temporal_dets(
                &pl,
                cpu_out,
                1e-3,
                cpu_gpu_box_tol,
                &format!("{tag} gpu vs cpu[{step_idx}]"),
            );
        }
        assert!(
            td_plan.plan_replays() >= 1,
            "{tag}: TemporalDetectEngine must replay GPU plan (refusal={:?})",
            td_plan.plan_refusal()
        );
    }
    (eager_cpu, cpu_steps)
}

#[track_caller]
pub fn assert_omni_forward_finite(model: &FoloOmniModel) {
    let _ng = no_grad();
    let cfg = model.config();
    let ([w, h], c, l) = (cfg.image_size, cfg.latent_channels, cfg.context_len);
    let mut rng = Rng::seed(1234);
    let x = super::randn_clamped([1, c, h, w], 0.5, &mut rng);
    let (head, neck, cls) = model.forward_vision(&x).unwrap();
    for t in [&head.box_raw, &head.cls_raw, &neck.n3, &neck.n4, &neck.n5, &cls[0]] {
        assert_all_finite(t, "forward_vision");
    }
    let ctx = super::randn_clamped([1, c * l, h, w], 0.5, &mut rng);
    let out = vel_step(
        model,
        &x,
        &ctx,
        &super::t_f32(&[0.5], [1]),
        &Tensor::zeros([1]),
        &super::t_u32(&vec![0u32; l], [1, l]),
        None,
        None,
        true,
    );
    assert_all_finite(&out.velocity, "velocity");
    assert_all_finite(&out.future_pyramid.unwrap().f3, "future_pyramid.f3");
}
