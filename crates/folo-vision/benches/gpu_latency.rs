//! Synchronised batch-1 forward latency breakdown (`cargo bench -p folo-vision --bench gpu_latency`).
//! Env: `FOLO_BENCH_SCALES`, `FOLO_BENCH_PRECISION`, `FOLO_BENCH_CALLS`, `FOLO_BENCH_GAP_MS`,
//! `FOLO_BENCH_SPINS`, `FOLO_BENCH_RAMP`, `FOLO_BENCH_ECORES`, `FOLO_BENCH_CALL`, `FOLO_BENCH_WEIGHTS`, `FOLO_BENCH_PLANS=toggle`.

mod common;

use std::hint::black_box;
use std::io::{BufRead, BufReader};
use std::process::{Child, Command, Stdio};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use common::{
    env_flag, env_list, env_str, for_gpu_configs, gpu_banner, gpu_init, gpu_load_or_fused, gpu_rand_input,
    gpu_warmup, ms, pct, prec_label,
};
use folo_core::backend::synchronize;
use folo_core::rng::Rng;
use folo_core::{Device, no_grad};
use folo_gpu::GpuContext;
use folo_nn::Module;
use folo_vision::model::FoloModel;
use folo_vision::nms::NmsConfig;
use folo_vision::predict::Precision;

#[cfg(target_arch = "x86_64")]
fn has_rdtscp() -> bool {
    static HAS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *HAS.get_or_init(|| {
        use core::arch::x86_64::__cpuid;
        #[allow(unused_unsafe)]
        unsafe {
            __cpuid(0x8000_0000).eax >= 0x8000_0001 && __cpuid(0x8000_0001).edx & (1 << 27) != 0
        }
    })
}

fn cpu() -> u32 {
    #[cfg(target_arch = "x86_64")]
    {
        if !has_rdtscp() {
            return u32::MAX;
        }
        let mut aux = 0;
        unsafe { core::arch::x86_64::__rdtscp(&mut aux) };
        aux & 0xfff
    }
    #[cfg(not(target_arch = "x86_64"))]
    u32::MAX
}

struct Call {
    enc: f64,
    sub: f64,
    wait: f64,
    cpus: [u32; 3],
}
impl Call {
    fn total(&self) -> f64 {
        self.enc + self.sub + self.wait
    }
}

struct Clocks {
    child: Child,
    lines: Option<JoinHandle<Vec<(Instant, String)>>>,
}
struct Sample {
    at: Instant,
    gr: f64,
    mem: f64,
    state: String,
    util: f64,
}
impl Clocks {
    fn start() -> Option<Self> {
        let mut child = Command::new("nvidia-smi")
            .args([
                "--query-gpu=clocks.gr,clocks.mem,pstate,utilization.gpu",
                "--format=csv,noheader,nounits",
                "-lms",
                "50",
            ])
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .ok()?;
        let out = child.stdout.take()?;
        let lines = std::thread::spawn(move || {
            BufReader::new(out).lines().map_while(Result::ok).map(|l| (Instant::now(), l)).collect()
        });
        Some(Self { child, lines: Some(lines) })
    }
    fn finish(mut self) -> Vec<Sample> {
        self.stop();
        self.lines
            .take()
            .and_then(|h| h.join().ok())
            .unwrap_or_default()
            .into_iter()
            .filter_map(|(at, line)| {
                let f: Vec<&str> = line.split(',').map(str::trim).collect();
                let [gr, mem, state, util, ..] = f.as_slice() else { return None };
                Some(Sample {
                    at,
                    gr: gr.parse().ok()?,
                    mem: mem.parse().ok()?,
                    state: (*state).to_string(),
                    util: util.parse().ok()?,
                })
            })
            .collect()
    }
    fn stop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
impl Drop for Clocks {
    fn drop(&mut self) {
        self.stop();
    }
}

fn summary(samples: &[&Sample]) -> String {
    if samples.is_empty() {
        return "n/a".into();
    }
    let col = |f: fn(&Sample) -> f64| samples.iter().map(|s| f(s)).collect::<Vec<f64>>();
    let (mut gr, mut mem, mut util) = (col(|s| s.gr), col(|s| s.mem), col(|s| s.util));
    let mut states = std::collections::BTreeMap::<&str, usize>::new();
    samples.iter().for_each(|s| *states.entry(s.state.as_str()).or_default() += 1);
    format!(
        "{} samples: graphics clock p10 {:.0} / p50 {:.0} / max {:.0} MHz, memory clock p10 {:.0} / p50 {:.0} MHz, \
         utilisation p50 {:.0}%, P-states {states:?}",
        samples.len(),
        pct(&mut gr, 0.1),
        pct(&mut gr, 0.5),
        pct(&mut gr, 1.0),
        pct(&mut mem, 0.1),
        pct(&mut mem, 0.5),
        pct(&mut util, 0.5),
    )
}

#[derive(Clone, Copy, PartialEq)]
enum Call0 {
    Forward,
    Candidates,
}

#[allow(clippy::too_many_arguments)]
fn run(
    scale: &str,
    dev: Device,
    ctx: &GpuContext,
    prec: Precision,
    tc: bool,
    calls: usize,
    gap: Duration,
    spins: &[Duration],
    spin0: Duration,
    e_cores: &[u32],
    what: Call0,
    toggle: bool,
) {
    ctx.set_tensor_cores(tc);
    ctx.set_wait_spin(spin0);
    let label = prec_label(prec, tc);
    let models: Vec<FoloModel> = [true, false][..1 + usize::from(toggle)]
        .iter()
        .map(|&p| {
            let m = gpu_load_or_fused(scale, dev, prec);
            m.eval();
            m.set_forward_plans(p);
            m
        })
        .collect();
    let (nms, _g) = (NmsConfig::default(), no_grad());
    let x = gpu_rand_input(1, dev, prec, &mut Rng::seed(0));
    let call = |m: usize| match what {
        Call0::Forward => drop(black_box(models[m].forward(&x).expect("forward"))),
        Call0::Candidates => drop(black_box(models[m].predict_candidates(&x, &nms).expect("candidates"))),
    };
    (0..models.len()).for_each(|m| gpu_warmup(dev, 25, || call(m)));
    if env_flag("FOLO_BENCH_RAMP") {
        ramp(dev, &|| call(0), &label, scale);
    }
    let spin_list: Vec<Option<Duration>> =
        if spins.is_empty() { vec![None] } else { spins.iter().copied().map(Some).collect() };
    let settings: Vec<(Option<Duration>, usize)> =
        spin_list.iter().flat_map(|&s| (0..models.len()).map(move |m| (s, m))).collect();
    let (n, clocks, mut i) = (settings.len(), Clocks::start(), 0usize);
    let mut logs: Vec<Vec<Call>> = settings.iter().map(|_| Vec::with_capacity(calls)).collect();
    while logs.iter().any(|l| l.len() < calls) {
        let block = i / 50;
        let k = (block % n + block / n) % n;
        i += 1;
        if logs[k].len() >= calls {
            continue;
        }
        let (spin, m) = settings[k];
        if let Some(spin) = spin {
            ctx.set_wait_spin(spin);
        }
        if !gap.is_zero() {
            std::thread::sleep(gap);
        }
        let (c0, t0) = (cpu(), Instant::now());
        call(m);
        let t1 = Instant::now();
        ctx.flush();
        let (t2, c1) = (Instant::now(), cpu());
        synchronize(dev).expect("sync");
        let (c2, t3) = (cpu(), Instant::now());
        logs[k].push(Call { enc: ms(t1 - t0), sub: ms(t2 - t1), wait: ms(t3 - t2), cpus: [c0, c1, c2] });
    }
    let clocks = clocks.map_or_else(
        || "nvidia-smi not available".into(),
        |c| summary(&c.finish().iter().collect::<Vec<_>>()),
    );
    let name = if what == Call0::Candidates { "candidates" } else { "forward" };
    println!(
        "\nfolo-{scale} {label} b1 {name}, {calls} synchronised calls per setting, {} ms sleep after each call",
        gap.as_millis()
    );
    if toggle {
        println!(
            " plans answered {} calls (last refusal {:?}); the plans-off model {}",
            models[0].plan_replays(),
            models[0].plan_refusal(),
            models[1].plan_replays()
        );
    }
    for ((spin, m), log) in settings.iter().zip(&logs) {
        let plans = if !toggle {
            ""
        } else if *m == 0 {
            ", plans on"
        } else {
            ", plans off"
        };
        match spin {
            Some(s) => println!(" wait spin {} us{plans}:", s.as_micros()),
            None => println!(" wait spin {} us (the context's){plans}:", ctx.wait_spin().as_micros()),
        }
        report(log, e_cores);
    }
    println!("  GPU: {clocks}");
}

fn ramp(dev: Device, forward: &dyn Fn(), label: &str, scale: &str) {
    const BUCKETS: usize = 40;
    let clocks = Clocks::start();
    std::thread::sleep(Duration::from_secs(2));
    let (start, mut buckets) = (Instant::now(), vec![Vec::new(); BUCKETS]);
    while start.elapsed() < Duration::from_secs(2) {
        let t = Instant::now();
        forward();
        synchronize(dev).expect("sync");
        buckets[((t - start).as_millis() as usize / 50).min(BUCKETS - 1)].push(ms(t.elapsed()));
    }
    let end = Instant::now();
    let cells = |b: &mut [Vec<f64>], digits: usize| {
        b.iter_mut()
            .enumerate()
            .filter(|(_, b)| !b.is_empty())
            .map(|(i, b)| format!("{}ms:{:.*}", i * 50, digits, pct(b, 0.5)))
            .collect::<Vec<_>>()
            .join(" ")
    };
    println!("\nfolo-{scale} {label} b1 after 2 s idle, median per 50 ms: {}", cells(&mut buckets, 2));
    let Some(clocks) = clocks else { return println!("  GPU: nvidia-smi not available") };
    let samples = clocks.finish();
    let idle: Vec<&Sample> = samples.iter().filter(|s| s.at < start).collect();
    let busy: Vec<&Sample> = samples.iter().filter(|s| s.at >= start && s.at <= end).collect();
    let mut gr = vec![Vec::new(); BUCKETS];
    busy.iter().for_each(|s| gr[((s.at - start).as_millis() as usize / 50).min(BUCKETS - 1)].push(s.gr));
    println!(
        "  graphics clock (MHz) per 50 ms: {}\n  GPU while idle: {}\n  GPU during the calls: {}",
        cells(&mut gr, 0),
        summary(&idle),
        summary(&busy)
    );
}

fn report(log: &[Call], e_cores: &[u32]) {
    let line = |name: &str, calls: &[&Call]| {
        let parts: Vec<String> = [
            ("total", Call::total as fn(&Call) -> f64),
            ("encode", |c| c.enc),
            ("submit", |c| c.sub),
            ("wait", |c| c.wait),
        ]
        .iter()
        .map(|(phase, f)| {
            let mut v: Vec<f64> = calls.iter().map(|c| f(c)).collect();
            format!(
                "{phase} p10 {:.2} p50 {:.2} p90 {:.2} p99 {:.2}",
                pct(&mut v, 0.1),
                pct(&mut v, 0.5),
                pct(&mut v, 0.9),
                pct(&mut v, 0.99)
            )
        })
        .collect();
        println!("  {name} ({} calls): {}", calls.len(), parts.join(" | "));
    };
    line("all", &log.iter().collect::<Vec<_>>());
    let p90 = pct(&mut log.iter().map(Call::total).collect::<Vec<_>>(), 0.9);
    line("slowest decile", &log.iter().filter(|c| c.total() >= p90).collect::<Vec<_>>());
    if !e_cores.is_empty() {
        let ec = |c: &&Call| c.cpus.iter().any(|p| e_cores.contains(p));
        line("touching a processor of FOLO_BENCH_ECORES", &log.iter().filter(ec).collect::<Vec<_>>());
        line("the other processors only", &log.iter().filter(|c| !ec(c)).collect::<Vec<_>>());
    }
    if log.iter().any(|c| c.cpus.contains(&u32::MAX)) {
        return println!("  processor numbers: not available (no rdtscp)");
    }
    let wait = log.iter().filter(|c| c.cpus[1] != c.cpus[2]).count();
    let call = log.iter().filter(|c| c.cpus[0] != c.cpus[2]).count();
    println!(
        "  calls whose thread changed processor across the wait (right before / after synchronize): {wait}; between the start of the call and the end of the wait: {call}"
    );
}

fn parse_cores(s: &str) -> Vec<u32> {
    let num = |v: &str| v.trim().parse::<u32>().expect("FOLO_BENCH_ECORES: e.g. 16-27");
    let mut cores = Vec::new();
    for part in s.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        match part.split_once('-') {
            Some((a, b)) => cores.extend(num(a)..=num(b)),
            None => cores.push(num(part)),
        }
    }
    cores
}

fn main() {
    let Some((dev, ctx)) = gpu_init("measure") else { return };
    gpu_banner("folo-vision GPU latency", &ctx);
    let calls: usize =
        env_str("FOLO_BENCH_CALLS", "1000").parse().ok().filter(|&n| n > 0).expect("FOLO_BENCH_CALLS >= 1");
    let gap = Duration::from_millis(env_str("FOLO_BENCH_GAP_MS", "0").parse().expect("FOLO_BENCH_GAP_MS"));
    let spins: Vec<Duration> = env_list("FOLO_BENCH_SPINS", "")
        .iter()
        .map(|s| Duration::from_micros(s.parse().expect("FOLO_BENCH_SPINS")))
        .collect();
    let e_cores = parse_cores(&env_str("FOLO_BENCH_ECORES", ""));
    let what = match env_str("FOLO_BENCH_CALL", "forward").as_str() {
        "forward" => Call0::Forward,
        "candidates" => Call0::Candidates,
        _ => panic!("FOLO_BENCH_CALL: forward or candidates"),
    };
    let (toggle, spin0) = (env_str("FOLO_BENCH_PLANS", "") == "toggle", ctx.wait_spin());
    for_gpu_configs(dev, &ctx, "n", "f32,f16tc", "\n", |scale, _, prec, on| {
        run(scale, dev, &ctx, prec, on, calls, gap, &spins, spin0, &e_cores, what, toggle);
    });
    ctx.set_wait_spin(spin0);
}
