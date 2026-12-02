//! Host cost of a fused GPU forward with the bind-group cache on and off, interleaved in one process.
//! Run with `cargo bench -p folo-vision --bench dispatch_ab`
//! (`FOLO_BENCH_SCALES`, `FOLO_BENCH_PRECISION`, `FOLO_BENCH_BATCH`, `FOLO_BENCH_ROUNDS`).

mod common;

use std::hint::black_box;
use std::time::Instant;

use common::{
    env_list, env_strict, gpu_fused_model, gpu_init, gpu_prec_ready_skip, gpu_rand_input, median, ms,
    parse_precisions, range_summary,
};
use folo_core::backend::synchronize;
use folo_core::no_grad;
use folo_core::rng::Rng;

fn main() {
    let Some((dev, ctx)) = gpu_init("measure") else { return };
    let rounds: usize = env_strict("FOLO_BENCH_ROUNDS", "12");
    println!(
        "folo-vision dispatch A/B on {} (bind-group cache on vs off, {rounds} rounds)",
        ctx.summary().name
    );
    let batches: Vec<usize> =
        env_list("FOLO_BENCH_BATCH", "1").iter().map(|b| b.parse().expect("batch")).collect();
    for scale in env_list("FOLO_BENCH_SCALES", "n") {
        for (_, prec, want_tc) in parse_precisions("f32,f16tc") {
            if !gpu_prec_ready_skip(dev, &ctx, prec, want_tc) {
                continue;
            }
            ctx.set_tensor_cores(want_tc);
            let model = gpu_fused_model(&scale, dev, prec);
            let _g = no_grad();
            for &batch in &batches {
                let x = gpu_rand_input(batch, dev, prec, &mut Rng::seed(0));
                let forward = || drop(black_box(model.forward(&x).expect("forward")));
                let mut res = [[Vec::new(), Vec::new(), Vec::new()], [Vec::new(), Vec::new(), Vec::new()]];
                for r in 0..rounds {
                    for m in if r % 2 == 0 { [0, 1] } else { [1, 0] } {
                        ctx.set_bind_cache(m == 0);
                        for _ in 0..5 {
                            forward();
                            synchronize(dev).expect("sync");
                        }
                        let (mut enc, mut call) = (Vec::new(), Vec::new());
                        for _ in 0..30 {
                            let t = Instant::now();
                            forward();
                            enc.push(ms(t.elapsed()));
                            synchronize(dev).expect("sync");
                            call.push(ms(t.elapsed()));
                        }
                        let t = Instant::now();
                        for _ in 0..30 {
                            forward();
                        }
                        synchronize(dev).expect("sync");
                        res[m][0].push(median(&mut enc));
                        res[m][1].push(median(&mut call));
                        res[m][2].push(ms(t.elapsed()) / 30.0);
                    }
                    let mode =
                        |m: usize| format!("{:.3} {:.3} {:.3}", res[m][0][r], res[m][1][r], res[m][2][r]);
                    println!(
                        "  folo-{scale} {prec}{} b{batch} round {r:>2} (encode, sync call, pipelined ms): on {}  off {}",
                        if want_tc { " tc" } else { "" },
                        mode(0),
                        mode(1)
                    );
                }
                ctx.set_bind_cache(true);
                let label = if want_tc { format!("{prec}, tensor cores") } else { prec.to_string() };
                println!("\nfolo-{scale} {label} b{batch} (ms: median over rounds, range)");
                for (i, metric) in ["encode", "synchronised call", "pipelined"].iter().enumerate() {
                    let (on, off) = (median(&mut res[0][i].clone()), median(&mut res[1][i].clone()));
                    println!(
                        "  {metric:<18} cache on {}  off {}  {:+.0}%",
                        range_summary(&res[0][i]),
                        range_summary(&res[1][i]),
                        (on / off - 1.0) * 100.0
                    );
                }
            }
        }
    }
}
