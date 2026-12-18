//! End-to-end paired GPU rollout benchmark comparing BEFORE vs AFTER fused WGSL kernel wiring
//! (`folo_gpu::group_norm_film_act` & `folo_gpu::qk_rmsnorm_rope2d`) on [`FlowWorldModel`] and
//! [`DiTWorldModel`] across `64x64`, `192x192`, and `320x96` in `F32` and `F16` (alternated paired rounds).

#[path = "common/mod.rs"]
mod common;

use std::time::Instant;

use common::{GpuBenchEnv, prep_eval, sync};
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::world::Action;
use folo_nn::Module;
use folo_world::model::{set_force_mha_qk_rope_override, set_fused_world_ops_override};
use folo_world::{
    BatchedRolloutEngine, DiTScale, DiTWorldConfig, DiTWorldModel, FlowWorldModel, OdeSolver, RolloutEngine,
    SampleConfig, WorldActionConfig, WorldModel, WorldModelConfig, WorldScale,
};

fn perturb_zero_inits(m: &dyn Module, seed: u64, std: f32) {
    let mut rng = Rng::seed(seed);
    let _ng = no_grad();
    for (name, p) in m.named_parameters() {
        if name.contains("film.proj.")
            || name.contains("out_film.proj.")
            || name.contains("out_conv.")
            || name.contains("adaln.proj.")
            || name.contains("final_film.proj.")
            || name.contains("final_proj.")
        {
            p.copy_from(&Tensor::randn(p.dims(), 0.0, std, &mut rng)).unwrap();
        }
    }
}

const PAIRS: usize = 5;
const WARMUP: usize = 4;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { 0.5 * (v[n / 2 - 1] + v[n / 2]) }
}

fn max_abs_diff(a: &Tensor, b: &Tensor) -> f32 {
    let av = a.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap();
    let bv = b.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap();
    av.into_iter().zip(bv).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

fn trace_dispatches(ctx: &folo_gpu::GpuContext, f: impl FnOnce() -> Tensor) -> (Tensor, usize) {
    ctx.trace_begin();
    let out = f();
    let ops = ctx.trace_end();
    (out, ops.len())
}

#[allow(clippy::too_many_arguments)]
fn bench_paired_rollout<W: WorldModel>(
    label: &str,
    dt_name: &str,
    ctx: &folo_gpu::GpuContext,
    dev: Device,
    build: impl Fn() -> W,
    init_ctx: &Tensor,
    ode_steps: usize,
    use_plans: bool,
    repeats: usize,
    force_mha_qk_rope: bool,
) {
    let m_base = build();
    let m_fused = build();

    // Verify single-step parity and traced GPU dispatch count.
    let (_b, _cc, h, w) = init_ctx.dims4().unwrap();
    let x_probe = Tensor::randn([1, 3, h, w], 0.0, 0.5, &mut Rng::seed(901))
        .to_dtype(m_base.weight_dtype())
        .unwrap()
        .to_device(dev)
        .unwrap();
    let ctx_probe = init_ctx.to_dtype(m_base.weight_dtype()).unwrap().to_device(dev).unwrap();
    let t_probe = Tensor::from_slice(&[0.5f32], [1]).unwrap().to_device(dev).unwrap();
    let tau_probe = Tensor::from_slice(&[0.0f32], [1]).unwrap().to_device(dev).unwrap();
    let act_probe = Tensor::from_slice(&[1u32, 2, 3, 4], [1, 4]).unwrap().to_device(dev).unwrap();

    let (y_u, ops_u, y_f, ops_f) = {
        let _ng = no_grad();
        set_force_mha_qk_rope_override(false);
        set_fused_world_ops_override(Some(false));
        let (yu, ou) = trace_dispatches(ctx, || {
            m_base.predict_velocity(&x_probe, &ctx_probe, &t_probe, &tau_probe, &act_probe).unwrap().velocity
        });
        set_fused_world_ops_override(Some(true));
        set_force_mha_qk_rope_override(force_mha_qk_rope);
        let (yf, of) = trace_dispatches(ctx, || {
            m_fused.predict_velocity(&x_probe, &ctx_probe, &t_probe, &tau_probe, &act_probe).unwrap().velocity
        });
        set_force_mha_qk_rope_override(false);
        (yu, ou, yf, of)
    };
    let max_err = max_abs_diff(&y_u, &y_f);

    let mut eng_u = RolloutEngine::new(m_base, SampleConfig::new(OdeSolver::Euler, ode_steps), 123).unwrap();
    eng_u.set_plans_enabled(use_plans);
    eng_u.reset_tensor(init_ctx.clone(), Some(123)).unwrap();

    let mut eng_f = RolloutEngine::new(m_fused, SampleConfig::new(OdeSolver::Euler, ode_steps), 123).unwrap();
    eng_f.set_plans_enabled(use_plans);
    eng_f.reset_tensor(init_ctx.clone(), Some(123)).unwrap();

    // Warm up both engines (compiles WGSL pipelines & ForwardPlans).
    set_force_mha_qk_rope_override(false);
    set_fused_world_ops_override(Some(false));
    for i in 0..WARMUP {
        let _ = eng_u.step(&Action::Discrete((i % 9) as u32)).unwrap();
    }
    sync(dev);

    set_fused_world_ops_override(Some(true));
    set_force_mha_qk_rope_override(force_mha_qk_rope);
    for i in 0..WARMUP {
        let _ = eng_f.step(&Action::Discrete((i % 9) as u32)).unwrap();
    }
    sync(dev);

    let mut ms_u = Vec::with_capacity(PAIRS);
    let mut ms_f = Vec::with_capacity(PAIRS);
    for p in 0..PAIRS {
        for j in 0..2 {
            let run_fused = (p + j) % 2 == 1;
            if run_fused {
                set_fused_world_ops_override(Some(true));
                set_force_mha_qk_rope_override(force_mha_qk_rope);
            } else {
                set_force_mha_qk_rope_override(false);
                set_fused_world_ops_override(Some(false));
            }
            sync(dev);
            let t0 = Instant::now();
            for i in 0..repeats {
                let act = Action::Discrete(((p * repeats + i) % 9) as u32);
                if run_fused {
                    let _ = eng_f.step(&act).unwrap();
                } else {
                    let _ = eng_u.step(&act).unwrap();
                }
            }
            sync(dev);
            let dt_ms = t0.elapsed().as_secs_f64() * 1000.0 / (repeats as f64);
            if run_fused {
                ms_f.push(dt_ms);
            } else {
                ms_u.push(dt_ms);
            }
        }
    }
    set_force_mha_qk_rope_override(false);
    set_fused_world_ops_override(None);

    let u = median(ms_u);
    let f = median(ms_f);
    let speedup = u / f;
    let hz_u = 1000.0 / u;
    let hz_f = 1000.0 / f;
    println!(
        "{label:<44} {dt_name:<3} | {u:7.3} ms ({hz_u:6.1} Hz) -> {f:7.3} ms ({hz_f:6.1} Hz) | {speedup:5.2}x | ops {ops_u:>3}->{ops_f:<3} | err {max_err:.2e}"
    );
}

#[allow(clippy::too_many_arguments)]
fn bench_paired_batched<W: WorldModel>(
    label: &str,
    dt_name: &str,
    ctx: &folo_gpu::GpuContext,
    dev: Device,
    build: impl Fn() -> W,
    init_ctx: &Tensor,
    batch: usize,
    repeats: usize,
) {
    let m_base = build();
    let m_fused = build();

    let (_b, _cc, h, w) = init_ctx.dims4().unwrap();
    let x_probe = Tensor::randn([batch, 3, h, w], 0.0, 0.5, &mut Rng::seed(902))
        .to_dtype(m_base.weight_dtype())
        .unwrap()
        .to_device(dev)
        .unwrap();
    let ctx_probe = Tensor::cat(&vec![init_ctx.clone(); batch], 0)
        .unwrap()
        .to_dtype(m_base.weight_dtype())
        .unwrap()
        .to_device(dev)
        .unwrap();
    let t_probe = Tensor::full([batch], 0.5f32).to_device(dev).unwrap();
    let tau_probe = Tensor::zeros([batch]).to_device(dev).unwrap();
    let act_probe = Tensor::from_vec(vec![1u32; batch * 4], [batch, 4]).unwrap().to_device(dev).unwrap();

    let (y_u, ops_u, y_f, ops_f) = {
        let _ng = no_grad();
        set_fused_world_ops_override(Some(false));
        let (yu, ou) = trace_dispatches(ctx, || {
            m_base.predict_velocity(&x_probe, &ctx_probe, &t_probe, &tau_probe, &act_probe).unwrap().velocity
        });
        set_fused_world_ops_override(Some(true));
        let (yf, of) = trace_dispatches(ctx, || {
            m_fused.predict_velocity(&x_probe, &ctx_probe, &t_probe, &tau_probe, &act_probe).unwrap().velocity
        });
        (yu, ou, yf, of)
    };
    let max_err = max_abs_diff(&y_u, &y_f);

    let mut eng_u =
        BatchedRolloutEngine::new(m_base, SampleConfig::new(OdeSolver::Euler, 1), batch, 123).unwrap();
    eng_u.reset_tensor_broadcast(init_ctx.clone(), Some(123)).unwrap();
    let mut eng_f =
        BatchedRolloutEngine::new(m_fused, SampleConfig::new(OdeSolver::Euler, 1), batch, 123).unwrap();
    eng_f.reset_tensor_broadcast(init_ctx.clone(), Some(123)).unwrap();
    let actions: Vec<Action> = (0..batch).map(|i| Action::Discrete((i % 9) as u32)).collect();

    set_fused_world_ops_override(Some(false));
    for _ in 0..WARMUP {
        let _ = eng_u.step_batch(&actions).unwrap();
    }
    sync(dev);
    set_fused_world_ops_override(Some(true));
    for _ in 0..WARMUP {
        let _ = eng_f.step_batch(&actions).unwrap();
    }
    sync(dev);

    let mut ms_u = Vec::with_capacity(PAIRS);
    let mut ms_f = Vec::with_capacity(PAIRS);
    for p in 0..PAIRS {
        for j in 0..2 {
            let run_fused = (p + j) % 2 == 1;
            set_fused_world_ops_override(Some(run_fused));
            sync(dev);
            let t0 = Instant::now();
            for _ in 0..repeats {
                if run_fused {
                    let _ = eng_f.step_batch(&actions).unwrap();
                } else {
                    let _ = eng_u.step_batch(&actions).unwrap();
                }
            }
            sync(dev);
            let dt_ms = t0.elapsed().as_secs_f64() * 1000.0 / (repeats as f64);
            if run_fused {
                ms_f.push(dt_ms);
            } else {
                ms_u.push(dt_ms);
            }
        }
    }
    set_fused_world_ops_override(None);

    let u = median(ms_u);
    let f = median(ms_f);
    let speedup = u / f;
    let br_u = (batch as f64) * 1000.0 / u;
    let br_f = (batch as f64) * 1000.0 / f;
    println!(
        "{label:<44} {dt_name:<3} | {u:7.3} ms ({br_u:6.0} br/s) -> {f:7.3} ms ({br_f:6.0} br/s) | {speedup:5.2}x | ops {ops_u:>3}->{ops_f:<3} | err {max_err:.2e}"
    );
}

fn main() {
    let Some(env) = GpuBenchEnv::init() else { return };
    env.print_adapter();
    let ctx = folo_gpu::context_for(env.dev).unwrap();
    println!("max_storage_buffers = {}", ctx.caps().max_storage_buffers);
    println!("Protocol: {PAIRS} alternated paired rounds (median ms/step, {WARMUP} warmup steps)");

    let dtypes = env.dtypes();

    println!("\n=== 1. FlowWorldModel (Nano, 1-step Euler) — Baseline vs Fused adagn_act ===");
    println!("{:-<124}", "");
    let flow_cases: &[(&str, [u32; 2], bool, usize)] = &[
        ("Flow-N 64x64 eager", [64, 64], false, 24),
        ("Flow-N 64x64 ForwardPlans", [64, 64], true, 24),
        ("Flow-N 192x192 eager", [192, 192], false, 12),
        ("Flow-N 192x192 ForwardPlans", [192, 192], true, 12),
        ("Flow-N 320x96 eager", [320, 96], false, 12),
        ("Flow-N 320x96 ForwardPlans", [320, 96], true, 12),
    ];
    for &(label, [w, h], plans, reps) in flow_cases {
        let init_ctx = Tensor::randn([1, 12, h as usize, w as usize], 0.0, 0.5, &mut Rng::seed(7));
        for &(dt_name, dtype) in &dtypes {
            let cfg = WorldModelConfig::new(
                WorldScale::Nano,
                [w, h],
                4,
                WorldActionConfig::Discrete { num_actions: 9 },
            );
            bench_paired_rollout(
                label,
                dt_name,
                &ctx,
                env.dev,
                || {
                    let m = FlowWorldModel::new(cfg.clone(), &mut Rng::seed(42)).unwrap();
                    perturb_zero_inits(&m, 43, 0.05);
                    prep_eval(m, dtype, env.dev)
                },
                &init_ctx,
                1,
                plans,
                reps,
                false,
            );
        }
    }
    let init_ctx_64 = Tensor::randn([1, 12, 64, 64], 0.0, 0.5, &mut Rng::seed(7));
    for &(dt_name, dtype) in &dtypes {
        let cfg = WorldModelConfig::new(
            WorldScale::Nano,
            [64, 64],
            4,
            WorldActionConfig::Discrete { num_actions: 9 },
        );
        bench_paired_batched(
            "Flow-N 64x64 B=16 ForwardPlans",
            dt_name,
            &ctx,
            env.dev,
            || {
                let m = FlowWorldModel::new(cfg.clone(), &mut Rng::seed(42)).unwrap();
                perturb_zero_inits(&m, 43, 0.05);
                prep_eval(m, dtype, env.dev)
            },
            &init_ctx_64,
            16,
            10,
        );
    }

    println!(
        "\n=== 2. DiTWorldModel (Nano DiffAttn, 1-step Euler) — Baseline vs Fused qk_rmsnorm_rope2d ==="
    );
    println!("{:-<124}", "");
    let dit_cases: &[(&str, [u32; 2], usize, bool, usize)] = &[
        ("DiT-N DiffAttn 64x64 p=4 eager", [64, 64], 4, false, 24),
        ("DiT-N DiffAttn 64x64 p=4 ForwardPlans", [64, 64], 4, true, 24),
        ("DiT-N DiffAttn 192x192 p=8 eager", [192, 192], 8, false, 12),
        ("DiT-N DiffAttn 192x192 p=8 ForwardPlans", [192, 192], 8, true, 12),
    ];
    for &(label, [w, h], patch, plans, reps) in dit_cases {
        let init_ctx = Tensor::randn([1, 12, h as usize, w as usize], 0.0, 0.5, &mut Rng::seed(7));
        for &(dt_name, dtype) in &dtypes {
            let cfg = DiTWorldConfig::from_scale(
                DiTScale::Nano,
                [w, h],
                4,
                WorldActionConfig::Discrete { num_actions: 9 },
            )
            .with_patch_size(patch)
            .with_diff_attn(true);
            bench_paired_rollout(
                label,
                dt_name,
                &ctx,
                env.dev,
                || {
                    let m = DiTWorldModel::new(cfg.clone(), &mut Rng::seed(42)).unwrap();
                    perturb_zero_inits(&m, 44, 0.05);
                    prep_eval(m, dtype, env.dev)
                },
                &init_ctx,
                1,
                plans,
                reps,
                false,
            );
        }
    }

    println!(
        "\n=== 3. DiTWorldModel (Nano Standard, 1-step Euler) — Packed QKV vs 7-buf qk_rmsnorm_rope2d ==="
    );
    println!("{:-<124}", "");
    for &(label, [w, h], patch, plans, reps) in &[
        ("DiT-N Std 64x64 p=4 ForwardPlans", [64, 64], 4, true, 24),
        ("DiT-N Std 192x192 p=8 ForwardPlans", [192, 192], 8, true, 12),
    ] {
        let init_ctx = Tensor::randn([1, 12, h as usize, w as usize], 0.0, 0.5, &mut Rng::seed(7));
        for &(dt_name, dtype) in &dtypes {
            let cfg = DiTWorldConfig::from_scale(
                DiTScale::Nano,
                [w, h],
                4,
                WorldActionConfig::Discrete { num_actions: 9 },
            )
            .with_patch_size(patch);
            bench_paired_rollout(
                label,
                dt_name,
                &ctx,
                env.dev,
                || {
                    let m = DiTWorldModel::new(cfg.clone(), &mut Rng::seed(42)).unwrap();
                    perturb_zero_inits(&m, 45, 0.05);
                    prep_eval(m, dtype, env.dev)
                },
                &init_ctx,
                1,
                plans,
                reps,
                true,
            );
        }
    }
}
