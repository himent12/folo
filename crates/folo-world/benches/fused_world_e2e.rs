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
        let mut ms = [Vec::with_capacity(PAIRS), Vec::with_capacity(PAIRS)];
        for p in 0..PAIRS {
            for j in 0..2 {
                let on = (p + j) % 2 == 1;
                self.select(on);
                let engine = if on { &mut *fused } else { &mut *base };
                sync(dev);
                let start = Instant::now();
                for i in 0..repeats {
                    step(engine, p * repeats + i);
                }
                sync(dev);
                let elapsed = start.elapsed().as_secs_f64() * 1000.0 / repeats as f64;
                ms[usize::from(on)].push(elapsed);
            }
        }
        self.reset_rope();
        set_fused_world_ops_override(None);
        let [base_ms, fused_ms] = ms;
        (median(base_ms), median(fused_ms))
    }
}

struct Suite {
    ctx: folo_gpu::GpuContext,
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
        let m_base = build();
        let m_fused = build();
        let (_, _, h, w) = init_ctx.dims4().unwrap();
        let (batch, seed) = match workload {
            Workload::Single { .. } => (1, 901),
            Workload::Batched(n) => (n, 902),
        };
        let x = Tensor::randn([batch, 3, h, w], 0.0, 0.5, &mut Rng::seed(seed))
            .to_dtype(m_base.weight_dtype())
            .unwrap()
            .to_device(dev)
            .unwrap();
        let (context, t, tau, action) = match workload {
            Workload::Single { .. } => (
                init_ctx.to_dtype(m_base.weight_dtype()).unwrap().to_device(dev).unwrap(),
                Tensor::from_slice(&[0.5f32], [1]).unwrap().to_device(dev).unwrap(),
                Tensor::from_slice(&[0.0f32], [1]).unwrap().to_device(dev).unwrap(),
                Tensor::from_slice(&[1u32, 2, 3, 4], [1, 4]).unwrap().to_device(dev).unwrap(),
            ),
            Workload::Batched(n) => (
                Tensor::cat(&vec![init_ctx.clone(); n], 0)
                    .unwrap()
                    .to_dtype(m_base.weight_dtype())
                    .unwrap()
                    .to_device(dev)
                    .unwrap(),
                Tensor::full([n], 0.5f32).to_device(dev).unwrap(),
                Tensor::zeros([n]).to_device(dev).unwrap(),
                Tensor::from_vec(vec![1u32; n * 4], [n, 4]).unwrap().to_device(dev).unwrap(),
            ),
        };
        let (y_u, ops_u, y_f, ops_f) = {
            let _ng = no_grad();
            let trace = |on, model: &W| {
                workload.select(on);
                self.ctx.trace_begin();
                let out = model.predict_velocity(&x, &context, &t, &tau, &action).unwrap().velocity;
                (out, self.ctx.trace_end().len())
            };
            let (a, na) = trace(false, &m_base);
            let (b, nb) = trace(true, &m_fused);
            workload.reset_rope();
            (a, na, b, nb)
        };
        let max_err = max_abs_diff(&y_u, &y_f);
        match workload {
            Workload::Single { plans, .. } => {
                let engine = |m| {
                    let mut eng = RolloutEngine::new(m, SampleConfig::new(OdeSolver::Euler, 1), 123).unwrap();
                    eng.set_plans_enabled(plans);
                    eng.reset_tensor(init_ctx.clone(), Some(123)).unwrap();
                    eng
                };
                let mut base = engine(m_base);
                let mut fused = engine(m_fused);
                let (u, f) = workload.paired_ms(dev, repeats, &mut base, &mut fused, |engine, i| {
                    let _ = engine.step(&Action::Discrete((i % 9) as u32)).unwrap();
                });
                let speedup = u / f;
                let hz_u = 1000.0 / u;
                let hz_f = 1000.0 / f;
                println!(
                    "{label:<44} {dt_name:<3} | {u:7.3} ms ({hz_u:6.1} Hz) -> {f:7.3} ms ({hz_f:6.1} Hz) | {speedup:5.2}x | ops {ops_u:>3}->{ops_f:<3} | err {max_err:.2e}"
                );
            }
            Workload::Batched(batch) => {
                let engine = |m| {
                    let mut eng =
                        BatchedRolloutEngine::new(m, SampleConfig::new(OdeSolver::Euler, 1), batch, 123)
                            .unwrap();
                    eng.reset_tensor_broadcast(init_ctx.clone(), Some(123)).unwrap();
                    eng
                };
                let mut base = engine(m_base);
                let mut fused = engine(m_fused);
                let actions: Vec<Action> = (0..batch).map(|i| Action::Discrete((i % 9) as u32)).collect();
                let (u, f) = workload.paired_ms(dev, repeats, &mut base, &mut fused, |engine, _| {
                    let _ = engine.step_batch(&actions).unwrap();
                });
                let speedup = u / f;
                let br_u = (batch as f64) * 1000.0 / u;
                let br_f = (batch as f64) * 1000.0 / f;
                println!(
                    "{label:<44} {dt_name:<3} | {u:7.3} ms ({br_u:6.0} br/s) -> {f:7.3} ms ({br_f:6.0} br/s) | {speedup:5.2}x | ops {ops_u:>3}->{ops_f:<3} | err {max_err:.2e}"
                );
            }
        }
    }
}

fn flow_builder(size: [u32; 2], dtype: DType, dev: Device) -> impl Fn() -> FlowWorldModel {
    let cfg =
        WorldModelConfig::new(WorldScale::Nano, size, 4, WorldActionConfig::Discrete { num_actions: 9 });
    move || {
        let m = FlowWorldModel::new(cfg.clone(), &mut Rng::seed(42)).unwrap();
        perturb_zero_inits(&m, 43, 0.05);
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

    let suite = Suite { ctx, dev: env.dev };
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
                let cfg = DiTWorldConfig::from_scale(
                    DiTScale::Nano,
                    size,
                    4,
                    WorldActionConfig::Discrete { num_actions: 9 },
                )
                .with_patch_size(patch)
                .with_diff_attn(diff_attn);
                let build = || {
                    let m = DiTWorldModel::new(cfg.clone(), &mut Rng::seed(42)).unwrap();
                    perturb_zero_inits(&m, if diff_attn { 44 } else { 45 }, 0.05);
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
