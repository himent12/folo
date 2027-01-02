//! Frozen forward plan ceiling bench (`cargo bench -p folo-vision --bench plan_gate`).
//! Env: `FOLO_BENCH_SCALES`, `FOLO_BENCH_PRECISION`, `FOLO_BENCH_BATCH`, `FOLO_BENCH_ROUNDS`, `FOLO_BENCH_CALLS`.

mod common;

use std::hint::black_box;

use common::{
    env_parsed_list, env_strict, for_gpu_configs, gpu_fused_model, gpu_init, gpu_rand_input, gpu_throughput,
    gpu_timed_call, gpu_warmup, mib, pct, range_summary,
};
use folo_core::backend::synchronize;
use folo_core::no_grad;
use folo_core::rng::Rng;

const MODES: [&str; 4] = ["forward", "replay", "frozen", "planned"];

fn main() {
    let Some((dev, ctx)) = gpu_init("measure") else { return };
    let (rounds, calls): (usize, usize) =
        (env_strict("FOLO_BENCH_ROUNDS", "12"), env_strict("FOLO_BENCH_CALLS", "60"));
    println!("folo-vision plan gate on {} (forward vs trace replays, {rounds} rounds)", ctx.summary().name);
    let batches: Vec<usize> = env_parsed_list("FOLO_BENCH_BATCH", "1");
    for_gpu_configs(dev, &ctx, "n", "f32,f16tc", "skipping ", |scale, _, prec, want_tc| {
        let (model, planned, _g) =
            (gpu_fused_model(scale, dev, prec), gpu_fused_model(scale, dev, prec), no_grad());
        planned.set_forward_plans(true);
        for &batch in &batches {
            let x = gpu_rand_input(batch, dev, prec, &mut Rng::seed(0));
            let forward = || drop(black_box(model.forward(&x).expect("forward")));
            let plan = || drop(black_box(planned.forward(&x).expect("forward")));
            (0..3).for_each(|_| plan());
            let replays = planned.plan_replays();
            plan();
            if planned.plan_replays() == replays {
                println!("  no plan: {:?}", planned.plan_refusal());
            }
            (0..10).for_each(|_| forward());
            synchronize(dev).expect("sync");
            ctx.trace_begin();
            forward();
            let ops = ctx.trace_end();
            synchronize(dev).expect("sync");
            let frozen = ctx.freeze(&ops).expect("freeze");
            let names = |k: &str| ops.iter().filter(|o| o.name == k).count();
            let (plans, bytes) = ctx.plan_stats();
            println!(
                "\nfolo-{scale} {prec}{} b{batch}: {} traced operations ({} copies, {} clears)\n  plans held by the context: {plans}, {:.1} MiB",
                if want_tc { " tc" } else { "" },
                ops.len(),
                names("copy"),
                names("clear"),
                mib(bytes)
            );
            let run = |m: usize| match m {
                0 => forward(),
                1 => ops.iter().for_each(|op| ctx.replay(op).expect("replay")),
                2 => ctx.replay_frozen(&frozen),
                _ => plan(),
            };
            let mut all: Vec<[Vec<f64>; 4]> = (0..4).map(|_| Default::default()).collect();
            let mut per_round: Vec<[Vec<f64>; 2]> = (0..4).map(|_| Default::default()).collect();
            let mut dispatches = [0u64; 4];
            for r in 0..rounds {
                let mut line = String::new();
                for k in 0..4 {
                    let m = (r + k) % 4;
                    gpu_warmup(dev, 5, || run(m));
                    let (d0, mut tot) = (ctx.work_stats().dispatches, Vec::with_capacity(calls));
                    for _ in 0..calls {
                        let (e, s, w) = gpu_timed_call(dev, &ctx, || run(m));
                        let t = e + s + w;
                        all[m].iter_mut().zip([e, s, w, t]).for_each(|(dst, val)| dst.push(val));
                        tot.push(t);
                    }
                    dispatches[m] = (ctx.work_stats().dispatches - d0) / calls as u64;
                    per_round[m][1].push(gpu_throughput(dev, 0, 30, || run(m)));
                    per_round[m][0].push(pct(&mut tot, 0.5));
                }
                (0..4).for_each(|m| {
                    line += &format!("  {} {:.3} / {:.3}", MODES[m], per_round[m][0][r], per_round[m][1][r])
                });
                println!("  round {r:>2} (sync call / pipelined ms):{line}");
            }
            println!("  dispatches per call: {dispatches:?}");
            for m in 0..4 {
                let [e, s, w, t] = &mut all[m];
                println!(
                    "  {:<8} call p50 {:.3} p90 {:.3} p99 {:.3} | enc p50 {:.3} sub {:.3} wait {:.3} | round medians {} | pipelined {}",
                    MODES[m],
                    pct(t, 0.5),
                    pct(t, 0.9),
                    pct(t, 0.99),
                    pct(e, 0.5),
                    pct(s, 0.5),
                    pct(w, 0.5),
                    range_summary(&per_round[m][0]),
                    range_summary(&per_round[m][1]),
                );
            }
            let (f, z, p) = (pct(&mut all[0][3], 0.5), pct(&mut all[2][3], 0.5), pct(&mut all[3][3], 0.5));
            println!(
                "  p50 against forward: frozen (the ceiling) {:+.1}%, planned {:+.1}%",
                (z / f - 1.0) * 100.0,
                (p / f - 1.0) * 100.0
            );
        }
    });
}
