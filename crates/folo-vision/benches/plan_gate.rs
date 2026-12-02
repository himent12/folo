//! The ceiling of a frozen forward plan: a fused GPU forward against two replays of its own trace, interleaved.
//! Run with `cargo bench -p folo-vision --bench plan_gate`
//! (`FOLO_BENCH_SCALES`, `FOLO_BENCH_PRECISION`, `FOLO_BENCH_BATCH`, `FOLO_BENCH_ROUNDS`, `FOLO_BENCH_CALLS`).

mod common;

use std::hint::black_box;
use std::time::Instant;

use common::{
    env_list, env_strict, gpu_fused_model, gpu_init, gpu_prec_ready_skip, gpu_rand_input, mib, ms,
    parse_precisions, pct, range_summary,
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
    let batches: Vec<usize> =
        env_list("FOLO_BENCH_BATCH", "1").iter().map(|b| b.parse().expect("batch")).collect();
    for scale in env_list("FOLO_BENCH_SCALES", "n") {
        for (_, prec, want_tc) in parse_precisions("f32,f16tc") {
            if !gpu_prec_ready_skip(dev, &ctx, prec, want_tc) {
                continue;
            }
            ctx.set_tensor_cores(want_tc);
            let (model, planned) = (gpu_fused_model(&scale, dev, prec), gpu_fused_model(&scale, dev, prec));
            planned.set_forward_plans(true);
            let _g = no_grad();
            for &batch in &batches {
                let x = gpu_rand_input(batch, dev, prec, &mut Rng::seed(0));
                let forward = || drop(black_box(model.forward(&x).expect("forward")));
                let plan = || drop(black_box(planned.forward(&x).expect("forward")));
                for _ in 0..3 {
                    plan();
                }
                let replays = planned.plan_replays();
                plan();
                if planned.plan_replays() == replays {
                    println!("  no plan: {:?}", planned.plan_refusal());
                }
                for _ in 0..10 {
                    forward();
                }
                synchronize(dev).expect("sync");
                ctx.trace_begin();
                forward();
                let ops = ctx.trace_end();
                synchronize(dev).expect("sync");
                let frozen = ctx.freeze(&ops).expect("freeze");
                let names = |k: &str| ops.iter().filter(|o| o.name == k).count();
                println!(
                    "\nfolo-{scale} {prec}{} b{batch}: {} traced operations ({} copies, {} clears)",
                    if want_tc { " tc" } else { "" },
                    ops.len(),
                    names("copy"),
                    names("clear")
                );
                let (plans, bytes) = ctx.plan_stats();
                println!("  plans held by the context: {plans}, {:.1} MiB", mib(bytes));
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
                        for _ in 0..5 {
                            run(m);
                            synchronize(dev).expect("sync");
                        }
                        let d0 = ctx.work_stats().dispatches;
                        let mut tot = Vec::with_capacity(calls);
                        for _ in 0..calls {
                            let t = Instant::now();
                            run(m);
                            let e = ms(t.elapsed());
                            ctx.flush();
                            let s = ms(t.elapsed());
                            synchronize(dev).expect("sync");
                            let w = ms(t.elapsed());
                            for (dst, val) in all[m].iter_mut().zip([e, s - e, w - s, w]) {
                                dst.push(val);
                            }
                            tot.push(w);
                        }
                        dispatches[m] = (ctx.work_stats().dispatches - d0) / calls as u64;
                        let t = Instant::now();
                        for _ in 0..30 {
                            run(m);
                        }
                        synchronize(dev).expect("sync");
                        per_round[m][1].push(ms(t.elapsed()) / 30.0);
                        per_round[m][0].push(pct(&mut tot, 0.5));
                    }
                    for m in 0..4 {
                        line +=
                            &format!("  {} {:.3} / {:.3}", MODES[m], per_round[m][0][r], per_round[m][1][r]);
                    }
                    println!("  round {r:>2} (sync call / pipelined ms):{line}");
                }
                println!("  dispatches per call: {dispatches:?}");
                for m in 0..4 {
                    let [e, s, w, t] = &mut all[m];
                    println!(
                        "  {:<8} call p50 {:.3} p90 {:.3} p99 {:.3} | enc p50 {:.3} sub {:.3} wait {:.3} | \
                         round medians {} | pipelined {}",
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
                let (f, z, p) =
                    (pct(&mut all[0][3], 0.5), pct(&mut all[2][3], 0.5), pct(&mut all[3][3], 0.5));
                println!(
                    "  p50 against forward: frozen (the ceiling) {:+.1}%, planned {:+.1}%",
                    (z / f - 1.0) * 100.0,
                    (p / f - 1.0) * 100.0
                );
            }
        }
    }
}
