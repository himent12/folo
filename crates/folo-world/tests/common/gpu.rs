//! Shared GPU adapter discovery, CPU/GPU parity, and `ForwardPlans::run_many` test helpers.
#![allow(dead_code)]

use std::sync::Arc;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor};
use folo_data::Image;
use folo_data::world::Action;
use folo_world::{OdeSolver, RolloutEngine, SampleConfig, WorldModel};

use super::asserts::{assert_all_finite, assert_close, assert_close_f32, assert_param_grads_close};
use super::builders::{disc_acts, flow_without_cfg_dropout, t_f32, t_u8};

/// Returns the shared hardware GPU device, or `None` (printing a skip note) if unavailable.
pub fn gpu() -> Option<Device> {
    let ctx = match folo_gpu::GpuContext::shared() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("note: skipping GPU test, no adapter: {e}");
            return None;
        }
    };
    if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
        eprintln!("note: skipping GPU test on software adapter {}", ctx.summary().name);
        return None;
    }
    folo_gpu::init().ok()
}

/// Returns the shared GPU device if it supports `shader-f16`.
pub fn gpu_f16() -> Option<Device> {
    gpu().filter(|_| folo_gpu::GpuContext::shared().is_ok_and(|c| c.caps().shader_f16))
}

/// Returns `&[F32, F16]` when `dev` supports F16 compute, else `&[F32]`.
pub fn gpu_dtypes(dev: Device) -> &'static [DType] {
    if folo_core::backend::computes_f16(dev) { &[DType::F32, DType::F16] } else { &[DType::F32] }
}

/// Builds `[x, ctx, t, tau]` trace inputs of spatial resolution `size x size` on `dev`.
pub fn trace_inputs(size: usize, dev: Device, rng: &mut Rng) -> [Tensor; 4] {
    [
        Tensor::randn([1, 3, size, size], 0.0, 0.5, rng).to_device(dev).unwrap(),
        Tensor::randn([1, 6, size, size], 0.0, 0.5, rng).to_device(dev).unwrap(),
        t_f32(&[0.5], [1]).to_device(dev).unwrap(),
        t_f32(&[0.0], [1]).to_device(dev).unwrap(),
    ]
}

/// Registers a fresh private `GpuContext` on `Device::Gpu(slot)` for isolated dispatch tracing.
pub fn private_gpu_ctx(slot: usize) -> (Arc<folo_gpu::GpuContext>, Device) {
    let pctx = folo_gpu::GpuContext::new().unwrap();
    let pdev = Device::Gpu(slot);
    folo_gpu::register(pctx.clone(), pdev).unwrap();
    (pctx, pdev)
}

/// Verifies `ForwardPlans::run_many` replays `predict_velocity` bit-identically across 4 invocations.
#[track_caller]
pub fn assert_velocity_plan_replay(model: &impl WorldModel, inputs: [&Tensor; 5], op: &'static str) {
    let plans = folo_gpu::ForwardPlans::new();
    plans.set_enabled(true);
    let mut snaps = Vec::new();
    for _ in 0..4 {
        let outs = plans
            .run_many(
                &[1],
                &inputs,
                &|visit| {
                    for nt in model.named_tensors() {
                        visit(&nt.tensor);
                    }
                },
                |ins| {
                    let y = model
                        .predict_velocity(ins[0], ins[1], ins[2], ins[3], ins[4])
                        .map_err(|e| folo_core::Error::InvalidArgument { op, msg: e.to_string() })?;
                    Ok::<Vec<Tensor>, folo_core::Error>(vec![y.velocity])
                },
            )
            .unwrap();
        snaps.push(outs[0].to_vec::<f32>().unwrap());
    }
    assert!(plans.replays() >= 2 && snaps[0] == snaps[3], "{op}: ForwardPlans bit-identical replay failed");
}

/// Verifies CPU vs GPU forward and `FlowObjective` backward parity for a `WorldModel`.
#[track_caller]
#[allow(clippy::too_many_arguments)]
pub fn assert_gpu_world_model_parity<W: WorldModel>(
    cpu_model: &W,
    gpu_model: &W,
    dev: Device,
    size: usize,
    mem_shape: Option<[usize; 4]>,
    act_c: &Tensor,
    tol: f32,
    grad_tol: f32,
    rng: &mut Rng,
) {
    let ctx_c_ch = 3 * cpu_model.config().context_len;
    let (xc, ctxc) = (
        Tensor::randn([2, 3, size, size], 0.0, 0.5, rng).requires_grad_(),
        Tensor::randn([2, ctx_c_ch, size, size], 0.0, 0.5, rng),
    );
    let (tc, tauc) = (t_f32(&[0.25, 0.75], [2]), t_f32(&[0.0, 0.3], [2]));
    let (xg, ctxg, tg, taug, actg) = (
        xc.detach().to_device(dev).unwrap().requires_grad_(),
        ctxc.to_device(dev).unwrap(),
        tc.to_device(dev).unwrap(),
        tauc.to_device(dev).unwrap(),
        act_c.to_device(dev).unwrap(),
    );
    let mem_c = mem_shape.map(|s| Tensor::randn(s, 0.0, 0.3, rng));
    let mem_g = mem_c.as_ref().map(|m| m.to_device(dev).unwrap());
    let yc = cpu_model.predict_velocity_with_memory(&xc, &ctxc, &tc, &tauc, act_c, mem_c.as_ref()).unwrap();
    let yg = gpu_model.predict_velocity_with_memory(&xg, &ctxg, &tg, &taug, &actg, mem_g.as_ref()).unwrap();
    assert_close(&yg.velocity, &yc.velocity, tol, tol, "gpu vel");
    assert_close(yg.reward.as_ref().unwrap(), yc.reward.as_ref().unwrap(), tol, tol, "gpu rew");
    assert_close(yg.done_logits.as_ref().unwrap(), yc.done_logits.as_ref().unwrap(), tol, tol, "gpu done");
    if mem_shape.is_some() {
        assert_close(yg.memory_out.as_ref().unwrap(), yc.memory_out.as_ref().unwrap(), tol, tol, "gpu mem");
    }
    let obj = flow_without_cfg_dropout(0.0);
    let (rewc, donec) = (t_f32(&[1.0, -0.5], [2]), t_u8(&[0, 1], [2]));
    let (rewg, doneg) = (rewc.to_device(dev).unwrap(), donec.to_device(dev).unwrap());
    let lc = obj
        .compute_loss(cpu_model, &xc.detach(), &ctxc, act_c, Some(&rewc), Some(&donec), &mut Rng::seed(33))
        .unwrap();
    let lg = obj
        .compute_loss(gpu_model, &xg.detach(), &ctxg, &actg, Some(&rewg), Some(&doneg), &mut Rng::seed(33))
        .unwrap();
    assert_close_f32(lg.total_value, lc.total_value, tol, 0.0, "gpu loss");
    let (gc, gg) = (lc.total.backward().unwrap(), lg.total.backward().unwrap());
    assert_param_grads_close(cpu_model, gpu_model, &gc, &gg, grad_tol, true, "gpu grad");
}

/// Runs a 4-step CPU vs GPU `RolloutEngine` Midpoint-2 parity check and asserts `ForwardPlans` replays.
#[track_caller]
pub fn assert_rollout_gpu_parity<W: WorldModel>(
    cpu_model: W,
    gpu_model: W,
    size: usize,
    seed: u64,
    rng: &mut Rng,
) -> RolloutEngine<W> {
    let ctx_ch = 3 * cpu_model.config().context_len;
    let init_ctx = Tensor::randn([1, ctx_ch, size, size], 0.0, 0.5, rng);
    let mut ce = RolloutEngine::new(cpu_model, SampleConfig::new(OdeSolver::Midpoint, 2), seed).unwrap();
    let mut ge = RolloutEngine::new(gpu_model, SampleConfig::new(OdeSolver::Midpoint, 2), seed).unwrap();
    ce.reset_tensor(init_ctx.clone(), Some(seed)).unwrap();
    ge.reset_tensor(init_ctx, Some(seed)).unwrap();
    for (i, a) in disc_acts(&[1, 2, 3, 0]).iter().enumerate() {
        assert_close(
            &ge.step(a).unwrap().frame,
            &ce.step(a).unwrap().frame,
            5e-3,
            5e-3,
            &format!("rollout {i}"),
        );
    }
    assert!(ge.plan_replays() >= 1, "refusal={:?}", ge.plan_refusal());
    ge
}

/// Steps a GPU `RolloutEngine` over `actions`, asserts all frames are finite and `plan_replays() >= min_replays`.
#[track_caller]
pub fn assert_rollout_plan_replays<W: WorldModel>(
    model: W,
    scfg: SampleConfig,
    init_frames: &[Image],
    actions: &[u32],
    seed: u64,
    min_replays: u64,
    label: &str,
) -> RolloutEngine<W> {
    let mut eng = RolloutEngine::new(model, scfg, seed).unwrap();
    eng.reset_frames(init_frames, Some(seed)).unwrap();
    for &a in actions {
        assert_all_finite(&eng.step(&Action::Discrete(a)).unwrap().frame, label);
    }
    assert!(eng.plan_replays() >= min_replays, "{label}: refusal={:?}", eng.plan_refusal());
    eng
}
