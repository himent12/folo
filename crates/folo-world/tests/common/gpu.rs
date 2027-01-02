//! Shared GPU adapter discovery, CPU/GPU parity, and `ForwardPlans::run_many` test helpers.
#![allow(dead_code)]

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::Image;
use folo_data::world::Action;
use folo_world::model::{set_force_mha_qk_rope_override, set_fused_world_ops_override};
use folo_world::{OdeSolver, RolloutEngine, SampleConfig, WorldModel};

use super::asserts::{
    assert_abs_lt, assert_all_finite, assert_close, assert_max_diff_le, assert_param_grads_close,
};
use super::builders::{
    disc_acts, flow_without_cfg_dropout, rand_x_ctx, rollout_e, t_f32, t_u8, to_dev, to_gpu_dt,
};

pub struct FusedGuard;
impl Drop for FusedGuard {
    fn drop(&mut self) {
        set_fused_world_ops_override(None);
        set_force_mha_qk_rope_override(false);
    }
}

/// Compare fused vs unfused GPU outputs; callers must hold [`FusedGuard`] because fused ops
/// remain enabled (`Some(true)`) on return.
#[track_caller]
pub fn assert_fused_vs_unfused(force_mha: bool, tol: f32, label: &str, mut eval_fn: impl FnMut() -> Tensor) {
    let _ng = no_grad();
    if force_mha {
        set_force_mha_qk_rope_override(false);
    }
    set_fused_world_ops_override(Some(false));
    let unfused = eval_fn();
    set_fused_world_ops_override(Some(true));
    if force_mha {
        set_force_mha_qk_rope_override(true);
    }
    let fused = eval_fn();
    if force_mha {
        set_force_mha_qk_rope_override(false);
    }
    assert_max_diff_le(&fused, &unfused, tol, label);
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_vel_inputs(
    dev: Device,
    dt: DType,
    x: &Tensor,
    ctx: &Tensor,
    t: &Tensor,
    tau: &Tensor,
    act: &Tensor,
    req_grad_x: bool,
) -> (Tensor, Tensor, Tensor, Tensor, Tensor) {
    (
        to_gpu_dt(x, dev, dt, req_grad_x),
        to_gpu_dt(ctx, dev, dt, false),
        to_gpu_dt(t, dev, dt, false),
        to_gpu_dt(tau, dev, dt, false),
        to_dev(act, dev),
    )
}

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

pub fn gpu_f16() -> Option<Device> {
    gpu().filter(|_| folo_gpu::GpuContext::shared().is_ok_and(|c| c.caps().shader_f16))
}

pub fn gpu_dtypes(dev: Device) -> &'static [DType] {
    if folo_core::backend::computes_f16(dev) { &[DType::F32, DType::F16] } else { &[DType::F32] }
}

pub fn prep_gpu<M: folo_nn::Module>(mut m: M, dev: Device, dt: DType, eval: bool) -> M {
    if dt != DType::F32 {
        m.to_dtype(dt).unwrap();
    }
    if !dev.is_cpu() {
        m.to_device(dev).unwrap();
    }
    if eval {
        m.eval();
    }
    m
}

pub fn trace_inputs(size: usize, dev: Device, rng: &mut Rng) -> [Tensor; 4] {
    [
        Tensor::randn([1, 3, size, size], 0.0, 0.5, rng),
        Tensor::randn([1, 6, size, size], 0.0, 0.5, rng),
        t_f32(&[0.5], [1]),
        t_f32(&[0.0], [1]),
    ]
    .map(|t| t.to_device(dev).unwrap())
}

pub fn private_gpu_ctx(slot: usize) -> (folo_gpu::GpuContext, Device) {
    let (pctx, pdev) = (folo_gpu::GpuContext::new().unwrap(), Device::Gpu(slot));
    folo_gpu::register(pctx.clone(), pdev).unwrap();
    (pctx, pdev)
}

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
                &|visit| model.named_tensors().iter().for_each(|nt| visit(&nt.tensor)),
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
    let (xc, ctxc) = rand_x_ctx(2, 3, cpu_model.config().context_len, size, size, 0.5, rng);
    let xc = xc.requires_grad_();
    let (tc, tauc) = (t_f32(&[0.25, 0.75], [2]), t_f32(&[0.0, 0.3], [2]));
    let (xg, ctxg, tg, taug, actg) = gpu_vel_inputs(dev, DType::F32, &xc, &ctxc, &tc, &tauc, act_c, true);
    let mem_c = mem_shape.map(|s| Tensor::randn(s, 0.0, 0.3, rng));
    let mem_g = mem_c.as_ref().map(|m| to_dev(m, dev));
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
    let (rewg, doneg) = (to_dev(&rewc, dev), to_dev(&donec, dev));
    let lc = obj
        .compute_loss(cpu_model, &xc.detach(), &ctxc, act_c, Some(&rewc), Some(&donec), &mut Rng::seed(33))
        .unwrap();
    let lg = obj
        .compute_loss(gpu_model, &xg.detach(), &ctxg, &actg, Some(&rewg), Some(&doneg), &mut Rng::seed(33))
        .unwrap();
    assert_abs_lt(lg.total_value, lc.total_value, tol, "gpu loss");
    assert_param_grads_close(
        cpu_model,
        gpu_model,
        &lc.total.backward().unwrap(),
        &lg.total.backward().unwrap(),
        grad_tol,
        true,
        "gpu grad",
    );
}

#[track_caller]
pub fn assert_rollout_gpu_parity<W: WorldModel>(
    cpu_model: W,
    gpu_model: W,
    size: usize,
    seed: u64,
    rng: &mut Rng,
) -> RolloutEngine<W> {
    let init_ctx = Tensor::randn([1, 3 * cpu_model.config().context_len, size, size], 0.0, 0.5, rng);
    let sc = SampleConfig::new(OdeSolver::Midpoint, 2);
    let (mut ce, mut ge) = (rollout_e(cpu_model, sc, seed), rollout_e(gpu_model, sc, seed));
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
    let mut eng = rollout_e(model, scfg, seed);
    eng.reset_frames(init_frames, Some(seed)).unwrap();
    for &a in actions {
        assert_all_finite(&eng.step(&Action::Discrete(a)).unwrap().frame, label);
    }
    assert!(eng.plan_replays() >= min_replays, "{label}: refusal={:?}", eng.plan_refusal());
    eng
}

/// Trace GPU kernel dispatch names emitted by `f` on `pctx`, returning `(output, op_names)`.
pub fn trace_op_names<T>(pctx: &folo_gpu::GpuContext, f: impl FnOnce() -> T) -> (T, Vec<&'static str>) {
    pctx.trace_begin();
    let out = f();
    let names = pctx.trace_end().into_iter().map(|o| o.name).collect();
    (out, names)
}
