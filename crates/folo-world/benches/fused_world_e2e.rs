//! End-to-end paired GPU rollout benchmark comparing BEFORE vs AFTER fused WGSL kernel wiring
//! (`folo_gpu::group_norm_film_act` & `folo_gpu::qk_rmsnorm_rope2d`) on [`FlowWorldModel`] and
//! [`DiTWorldModel`] across `64x64`, `192x192`, and `320x96` in `F32` and `F16` (alternated paired rounds).

#[path = "common/mod.rs"]
mod common;

use common::{
    GpuBenchEnv, alternating_rounds, dit_cfg, median_f64, perturb_named, prep_eval, sync, to_cpu_f32,
    trace_ops,
};
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::world::Action;
use folo_world::model::{set_force_mha_qk_rope_override, set_fused_world_ops_override};
use folo_world::{
    BatchedRolloutEngine, DiTScale, DiTWorldModel, FlowWorldModel, OdeSolver, RolloutEngine, SampleConfig,
    WorldActionConfig, WorldModel, WorldModelConfig, WorldScale,
};

const ZERO_INIT_PATS: &[&str] =
    &["film.proj.", "out_film.proj.", "out_conv.", "adaln.proj.", "final_film.proj.", "final_proj."];
const PAIRS: usize = 5;
const WARMUP: usize = 4;

fn max_abs_diff(a: &Tensor, b: &Tensor) -> f32 {
    to_cpu_f32(a).into_iter().zip(to_cpu_f32(b)).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

// Single rollouts set the attention override explicitly. Batched Flow measurements
// leave it untouched, even when clearing the fused-kernel override.
#[derive(Clone, Copy)]
enum Workload {
    Single { plans: bool, force_rope: bool },
    Batched(usize),
}

impl Workload {
    fn select(self, fused: bool) {
        if !fused {
            self.reset_rope();
        }
        set_fused_world_ops_override(Some(fused));
        if fused && let Self::Single { force_rope, .. } = self {
            set_force_mha_qk_rope_override(force_rope);
        }
    }

    fn reset_rope(self) {
        if let Self::Single { .. } = self {
            set_force_mha_qk_rope_override(false);
        }
    }

    fn paired_ms<E>(
        self,
        dev: Device,
        repeats: usize,
        base: &mut E,
        fused: &mut E,
        step: impl Fn(&mut E, usize),
    ) -> (f64, f64) {
        for (on, engine) in [(false, &mut *base), (true, &mut *fused)] {
            self.select(on);
            for i in 0..WARMUP {
                step(engine, i);
            }
            sync(dev);
        }
        let mut ms = alternating_rounds(dev, PAIRS, repeats, 1000.0, |i, step_idx| {
            let on = i == 1;
            self.select(on);
            step(if on { &mut *fused } else { &mut *base }, step_idx);
        });
        self.reset_rope();
        set_fused_world_ops_override(None);
        (median_f64(&mut ms[0]), median_f64(&mut ms[1]))
    }
}

struct Suite {
    dev: Device,
}

impl Suite {
    fn compare<W: WorldModel>(
        &self,
        label: &str,
        dt_name: &str,
        init_ctx: &Tensor,
        workload: Workload,
        repeats: usize,
        build: impl Fn() -> W,
    ) {
        let dev = self.dev;
        let (m_base, m_fused) = (build(), build());
        let (_, _, h, w) = init_ctx.dims4().unwrap();
        let (batch, seed) = match workload {
            Workload::Single { .. } => (1, 901),
            Workload::Batched(n) => (n, 902),
        };
        let dt = m_base.weight_dtype();
        let (x, context, t, tau, action) = (
            Tensor::randn_on([batch, 3, h, w], 0.0, 0.5, dt, dev, &mut Rng::seed(seed)).unwrap(),
            Tensor::cat(&vec![init_ctx.clone(); batch], 0)
                .unwrap()
                .to_dtype(dt)
                .unwrap()
                .to_device(dev)
                .unwrap(),
            Tensor::full([batch], 0.5f32).to_device(dev).unwrap(),
            Tensor::zeros([batch]).to_device(dev).unwrap(),
            Tensor::from_vec(
                if batch == 1 { vec![1u32, 2, 3, 4] } else { vec![1u32; batch * 4] },
                [batch, 4],
            )
            .unwrap()
            .to_device(dev)
            .unwrap(),
        );
        let (y_u, ops_u, y_f, ops_f) = {
            let _ng = no_grad();
            let trace = |on, model: &W| {
                workload.select(on);
                trace_ops(dev, || model.predict_velocity(&x, &context, &t, &tau, &action).unwrap().velocity)
            };
            let ((a, na), (b, nb)) = (trace(false, &m_base), trace(true, &m_fused));
            workload.reset_rope();
            (a, na, b, nb)
        };
        let max_err = max_abs_diff(&y_u, &y_f);
        let (u, f, unit, scale) = match workload {
            Workload::Single { plans, .. } => {
                let mk = |m| {
                    let mut eng = RolloutEngine::new(m, SampleConfig::new(OdeSolver::Euler, 1), 123).unwrap();
                    eng.set_plans_enabled(plans);
                    eng.reset_tensor(init_ctx.clone(), Some(123)).unwrap();
                    eng
                };
                let (mut base, mut fused) = (mk(m_base), mk(m_fused));
                let (u, f) = workload.paired_ms(dev, repeats, &mut base, &mut fused, |e, i| {
                    let _ = e.step(&Action::Discrete((i % 9) as u32)).unwrap();
                });
                (u, f, "Hz", 1000.0)
            }
            Workload::Batched(batch) => {
                let mk = |m| {
                    let mut eng =
                        BatchedRolloutEngine::new(m, SampleConfig::new(OdeSolver::Euler, 1), batch, 123)
                            .unwrap();
                    eng.reset_tensor_broadcast(init_ctx.clone(), Some(123)).unwrap();
                    eng
                };
                let (mut base, mut fused) = (mk(m_base), mk(m_fused));
                let actions: Vec<Action> = (0..batch).map(|i| Action::Discrete((i % 9) as u32)).collect();
                let (u, f) = workload.paired_ms(dev, repeats, &mut base, &mut fused, |e, _| {
                    let _ = e.step_batch(&actions).unwrap();
                });
                (u, f, "br/s", (batch as f64) * 1000.0)
            }
        };
        println!(
            "{label:<44} {dt_name:<3} | {u:7.3} ms ({:6.1} {unit}) -> {f:7.3} ms ({:6.1} {unit}) | {:5.2}x | ops {ops_u:>3}->{ops_f:<3} | err {max_err:.2e}",
            scale / u,
            scale / f,
            u / f
        );
    }
}

fn flow_builder(size: [u32; 2], dtype: DType, dev: Device) -> impl Fn() -> FlowWorldModel {
    let cfg =
        WorldModelConfig::new(WorldScale::Nano, size, 4, WorldActionConfig::Discrete { num_actions: 9 });
    move || {
        let m = FlowWorldModel::new(cfg.clone(), &mut Rng::seed(42)).unwrap();
        perturb_named(&m, ZERO_INIT_PATS, 0.05, &mut Rng::seed(43));
        prep_eval(m, dtype, dev)
    }
}

fn initial_context([w, h]: [u32; 2]) -> Tensor {
    Tensor::randn([1, 12, h as usize, w as usize], 0.0, 0.5, &mut Rng::seed(7))
}

fn main() {
    let Some(env) = GpuBenchEnv::init() else { return };
    env.print_adapter();
    let ctx = folo_gpu::context_for(env.dev).unwrap();
    println!("max_storage_buffers = {}", ctx.caps().max_storage_buffers);
    println!("Protocol: {PAIRS} alternated paired rounds (median ms/step, {WARMUP} warmup steps)");

    let suite = Suite { dev: env.dev };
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
    for &(label, size, plans, reps) in flow_cases {
        let init_ctx = initial_context(size);
        for &(dt_name, dtype) in &dtypes {
            let workload = Workload::Single { plans, force_rope: false };
            suite.compare(label, dt_name, &init_ctx, workload, reps, flow_builder(size, dtype, env.dev));
        }
    }
    let init_ctx_64 = initial_context([64, 64]);
    for &(dt_name, dtype) in &dtypes {
        suite.compare(
            "Flow-N 64x64 B=16 ForwardPlans",
            dt_name,
            &init_ctx_64,
            Workload::Batched(16),
            10,
            flow_builder([64, 64], dtype, env.dev),
        );
    }

    let bench_dit = |cases: &[(&str, [u32; 2], usize, bool, usize)], diff_attn: bool| {
        for &(label, size, patch, plans, reps) in cases {
            let init_ctx = initial_context(size);
            for &(dt_name, dtype) in &dtypes {
                let cfg = dit_cfg(DiTScale::Nano, size, patch, None, false).with_diff_attn(diff_attn);
                let build = || {
                    let m = DiTWorldModel::new(cfg.clone(), &mut Rng::seed(42)).unwrap();
                    perturb_named(&m, ZERO_INIT_PATS, 0.05, &mut Rng::seed(if diff_attn { 44 } else { 45 }));
                    prep_eval(m, dtype, env.dev)
                };
                let workload = Workload::Single { plans, force_rope: !diff_attn };
                suite.compare(label, dt_name, &init_ctx, workload, reps, build);
            }
        }
    };

    println!(
        "\n=== 2. DiTWorldModel (Nano DiffAttn, 1-step Euler) — Baseline vs Fused qk_rmsnorm_rope2d ==="
    );
    println!("{:-<124}", "");
    bench_dit(
        &[
            ("DiT-N DiffAttn 64x64 p=4 eager", [64, 64], 4, false, 24),
            ("DiT-N DiffAttn 64x64 p=4 ForwardPlans", [64, 64], 4, true, 24),
            ("DiT-N DiffAttn 192x192 p=8 eager", [192, 192], 8, false, 12),
            ("DiT-N DiffAttn 192x192 p=8 ForwardPlans", [192, 192], 8, true, 12),
        ],
        true,
    );

    println!(
        "\n=== 3. DiTWorldModel (Nano Standard, 1-step Euler) — Packed QKV vs 7-buf qk_rmsnorm_rope2d ==="
    );
    println!("{:-<124}", "");
    bench_dit(
        &[
            ("DiT-N Std 64x64 p=4 ForwardPlans", [64, 64], 4, true, 24),
            ("DiT-N Std 192x192 p=8 ForwardPlans", [192, 192], 8, true, 12),
        ],
        false,
    );
}
