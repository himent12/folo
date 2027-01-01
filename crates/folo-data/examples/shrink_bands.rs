//! Experiment, not for `main`: how long does a CPU need to shrink a picture while it copies it for the
//! card? Only the CPU half, no card. `cargo run --release -p folo-data --example shrink_bands [ROUNDS, 30] [CALLS, 15]`
//!
//! Before every picture the threads sleep for 1 ms, as between two real predictions. `work` is the shrinking in bands minus
//! an empty job in the same round, `empty` is the waking of the threads.
//!
//! The pictures of most rows fit into half of the L3 cache, as in the runs that the lines come from. `1080p, not in the
//! cache` goes through twice as many bytes as the L3 cache holds and is for information only.
//!
//! Lines, fixed before any run, for `work` at 1080p with 8 threads. Zen 2: up to 0.13 ms go on, up to 0.39 ms open for PCs
//! with slow transfers but no PR, above that closed. Newer CPUs: 0.08 and 0.24 ms. Where the 8 threads share fewer than 8
//! real cores, or a core runs below 2 GHz, only a pass counts.
//!
//! The CPU time that other guests take is measured before the start and in every round, both in the calls and right before
//! them with 8 busy threads.

use std::hint::black_box;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use folo_data::{Image, Letterbox, LetterboxOptions, PAD_VALUE, par};
use rayon::prelude::*;
use rayon::{ThreadPool, ThreadPoolBuilder};

/// More than this share of the CPU time taken by other guests spoils a round, for all variants alike.
const STOLEN: f64 = 0.04;
const VARIANTS: [&str; 4] = ["empty", "bands", "whole", "copy"];

fn read(path: &str) -> String {
    std::fs::read_to_string(path).unwrap_or_default()
}

/// Stolen and wanted ticks of the host, and the microseconds that a container limit held us back.
fn taken() -> [f64; 3] {
    let stat = read("/proc/stat");
    let t: Vec<f64> =
        stat.lines().next().unwrap_or("").split_whitespace().skip(1).flat_map(str::parse).collect();
    let limit = read("/sys/fs/cgroup/cpu.stat");
    let held = limit.lines().find_map(|l| l.strip_prefix("throttled_usec ")?.parse().ok()).unwrap_or(0.0);
    match t[..] {
        [user, nice, system, _, _, irq, soft, steal, ..] => {
            [steal, user + nice + system + irq + soft + steal, held]
        }
        _ => [0.0, 0.0, held],
    }
}

/// The share of the wanted CPU time that others took since `before`. A container limit counts as all of it.
fn lost(before: [f64; 3]) -> f64 {
    let now = taken();
    if now[2] > before[2] { 1.0 } else { (now[0] - before[0]) / (now[1] - before[1]).max(1.0) }
}

/// The share that others take while `n` threads are busy for `ms`.
fn lost_under_load(n: usize, ms: u64) -> f64 {
    let before = taken();
    with_busy(n, || std::thread::sleep(Duration::from_millis(ms)));
    lost(before)
}

/// The clock of one core in GHz, from a chain of multiplications (3 cycles) and exclusive ors (1 cycle).
fn clock() -> f64 {
    let (start, n) = (Instant::now(), 50_000_000_u64);
    black_box((0..n).fold(black_box(1_u64), |x, i| x.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ i));
    (4 * n) as f64 / start.elapsed().as_secs_f64() / 1e9
}

/// Bytes of the L3 cache that the first core uses, and the number of real cores, as far as the system tells.
fn cache_and_cores(cpuinfo: &str) -> (Option<usize>, usize) {
    let size = read("/sys/devices/system/cpu/cpu0/cache/index3/size");
    let l3 = size.trim().strip_suffix('K').and_then(|k| k.parse::<usize>().ok()).map(|k| k << 10);
    let mut real: Vec<_> = cpuinfo
        .split("\n\n")
        .map(|cpu| cpu.lines().filter(|l| l.starts_with("physical id") || l.starts_with("core id")).collect())
        .filter(|ids: &Vec<&str>| !ids.is_empty())
        .collect();
    real.sort();
    real.dedup();
    (l3, real.len())
}

fn picture(w: u32, h: u32, seed: u32) -> Image {
    let noise = |i: u32| (i.wrapping_add(seed * 977).wrapping_mul(2_654_435_761) >> 13) as u8;
    Image::from_raw(w, h, (0..w * h * 3).map(noise).collect()).unwrap()
}

fn geometry(w: u32, h: u32, to: [u32; 2]) -> Letterbox {
    let lb = Letterbox::compute(w, h, to[0], to[1], &LetterboxOptions::default());
    assert_eq!((lb.resized, lb.out), (to, to), "{w}x{h} has padding");
    lb
}

/// With one thread the calling thread works alone, as a real prediction would.
fn on(pool: &ThreadPool, job: impl FnOnce() + Send) {
    if pool.current_num_threads() == 1 { par::serial(job) } else { pool.install(job) }
}

/// The bands give the bits of the whole picture, which are those of `apply`.
fn check_bits(pools: &[ThreadPool]) {
    // The last three have no height that is a multiple of a band.
    for (w, h, to) in [
        (1920, 1080, [640, 360]),
        (3840, 2160, [640, 360]),
        (1280, 720, [640, 360]),
        (1917, 1077, [639, 359]),
        (3834, 2154, [639, 359]),
        (1278, 722, [639, 361]),
    ] {
        let (img, lb) = (picture(w, h, 3), geometry(w, h, to));
        let rgb = lb.apply(&img, PAD_VALUE).data;
        let want: Vec<u32> =
            rgb.as_chunks::<3>().0.iter().map(|&[r, g, b]| u32::from_le_bytes([r, g, b, 0])).collect();
        for pool in pools {
            let mut got = [vec![1; want.len()], vec![2; want.len()]];
            let [bands, whole] = &mut got;
            on(pool, || lb.apply_rgb0_in_bands(&img, bands));
            on(pool, || lb.apply_rgb0_u8(&img, PAD_VALUE, whole));
            assert!(
                got.iter().all(|g| *g == want),
                "other bits for {w}x{h} with {} threads",
                pool.current_num_threads()
            );
        }
    }
    println!(
        "bits: the same in bands, as a whole and through `apply`, 6 sizes, {} thread counts",
        pools.len()
    );
}

struct Case {
    name: &'static str,
    pictures: Vec<Image>,
    lb: Letterbox,
    threads: &'static [usize],
}

/// Median of the calls of one variant, in ms.
fn time(
    variant: &str,
    case: &Case,
    pool: &ThreadPool,
    calls: usize,
    next: &mut usize,
    full: &mut [u8],
    small: &mut [u32],
) -> f64 {
    let mut times: Vec<f64> = (0..calls)
        .map(|_| {
            let img = &case.pictures[*next % case.pictures.len()];
            *next += 1;
            std::thread::sleep(Duration::from_millis(1));
            let start = Instant::now();
            match variant {
                "empty" => on(pool, || {
                    (0..2 * pool.current_num_threads()).into_par_iter().for_each(|i| _ = black_box(i))
                }),
                "bands" => on(pool, || case.lb.apply_rgb0_in_bands(black_box(img), small)),
                "whole" => on(pool, || case.lb.apply_rgb0_u8(black_box(img), PAD_VALUE, small)),
                _ => on(pool, || {
                    let full = &mut full[..img.data.len()];
                    if par::is_serial() {
                        full.copy_from_slice(&img.data);
                    } else {
                        full.par_chunks_mut(1 << 18)
                            .zip(img.data.par_chunks(1 << 18))
                            .for_each(|(d, s)| d.copy_from_slice(s));
                    }
                }),
            }
            let ms = start.elapsed().as_secs_f64() * 1e3;
            black_box((&*small, &*full));
            ms
        })
        .collect();
    median(&mut times)
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    if v.is_empty() { f64::NAN } else { (v[(v.len() - 1) / 2] + v[v.len() / 2]) / 2.0 }
}

/// The median and the order statistics that hold it in 95% of cases.
fn interval(mut v: Vec<f64>) -> String {
    let (m, n) = (median(&mut v), v.len() as f64);
    let low = ((n - 1.96 * n.sqrt()) / 2.0).floor().max(1.0) as usize - 1;
    if v.is_empty() {
        "nothing".into()
    } else {
        format!("{m:.3} ({:.3} to {:.3})", v[low], v[v.len() - 1 - low])
    }
}

/// Runs `job` while `n` other threads are busy.
fn with_busy<R>(n: usize, job: impl FnOnce() -> R) -> R {
    let stop = AtomicBool::new(false);
    std::thread::scope(|s| {
        for _ in 0..n {
            s.spawn(|| {
                while !stop.load(Ordering::Relaxed) {
                    black_box((0..10_000_u64).fold(1, |a, b| black_box(a ^ b)));
                }
            });
        }
        let result = job();
        stop.store(true, Ordering::Relaxed);
        result
    })
}

fn main() {
    let args: Vec<usize> = std::env::args().skip(1).map(|a| a.parse().expect("a number")).collect();
    let (rounds, calls) = (args.first().copied().unwrap_or(30), args.get(1).copied().unwrap_or(15));
    let info = read("/proc/cpuinfo");
    let field = |name: &str| {
        let line = info.lines().find(|l| l.split(':').next().unwrap_or("").trim() == name);
        line.and_then(|l| l.split(": ").nth(1)).unwrap_or("?").to_string()
    };
    let cores = std::thread::available_parallelism().unwrap().get();
    let zen2 = field("cpu family") == "23" && field("model").parse().is_ok_and(|m: u32| m >= 0x31);
    let cpu = format!("{}{}", field("model name"), if zen2 { " [Zen 2]" } else { "" });
    let (l3, real) = cache_and_cores(&info);
    println!(
        "{cpu}, {cores} CPUs for us on {real} real cores, cpu.max {}",
        read("/sys/fs/cgroup/cpu.max").trim()
    );
    let pools: Vec<_> = [1, 4, 8].map(|n| ThreadPoolBuilder::new().num_threads(n).build().unwrap()).into();
    check_bits(&pools);

    // An idle host shows nothing about stolen time, so it is measured under load. Two calm tries in a row are needed.
    let mut calm = 0;
    for _ in 0..12 {
        let worst = [1, 4, 8].map(|n| lost_under_load(n.min(cores), 2000));
        println!("taken by others with 1, 4, 8 busy threads: {:.1?}%", worst.map(|v| 100.0 * v));
        calm = if worst.iter().all(|&v| v <= STOLEN) { calm + 1 } else { 0 };
        if calm == 2 {
            break;
        }
    }
    if calm < 2 {
        println!("RESULT: none, the host is too busy. Nothing was timed");
        std::process::exit(3);
    }

    // Without a word about the cache: one picture, and 512 MB.
    let (inside, outside) = l3.map_or((1, 512 << 20), |l3| (l3 / 2, (2 * l3).min(1 << 30)));
    println!(
        "L3 cache: {l3:?} bytes, pictures of {inside} bytes in a row, or of {outside} bytes in the row outside"
    );
    let case = |name, w: u32, h: u32, bytes: usize, threads| Case {
        name,
        pictures: (0..(bytes / (w * h * 3) as usize).max(1)).map(|seed| picture(w, h, seed as u32)).collect(),
        lb: geometry(w, h, [640, 360]),
        threads,
    };
    let cases = [
        case("1080p", 1920, 1080, inside, &[1, 4, 8]),
        case("1080p, not in the cache", 1920, 1080, outside, &[8]),
        case("4K", 3840, 2160, inside, &[1, 4, 8]),
        case("720p", 1280, 720, inside, &[1]),
    ];
    let jobs: Vec<_> = (0..cases.len())
        .flat_map(|c| cases[c].threads.iter().map(move |&n| (c, n)))
        .flat_map(|(c, n)| VARIANTS.iter().map(move |&v| (c, n, v)))
        .filter(|&(_, n, v)| n > 1 || v != "empty")
        .collect();
    let (mut full, mut small) = (vec![0; 3840 * 2160 * 3], vec![0; 640 * 360]);
    let others = cores.saturating_sub(8).max(2);
    for (load, busy) in [("quiet", 0), ("others busy", others)] {
        let mut times = vec![Vec::new(); jobs.len()];
        let (mut spoiled, mut next, mut ghz) = (0, 0, clock());
        with_busy(busy, || {
            for round in 0..rounds + 1 {
                let probe = lost_under_load(cores.min(8), 250);
                let before = taken();
                let mut row = vec![0.0; jobs.len()];
                for k in 0..jobs.len() {
                    let at = (k + round * 7) % jobs.len();
                    let (c, threads, variant) = jobs[at];
                    let pool = pools.iter().find(|p| p.current_num_threads() == threads).unwrap();
                    row[at] = time(variant, &cases[c], pool, calls, &mut next, &mut full, &mut small);
                }
                // The first round fills caches and the memory of the allocator.
                if round == 0 {
                } else if lost(before).max(probe) > STOLEN {
                    spoiled += 1;
                } else {
                    times.iter_mut().zip(row).for_each(|(t, ms)| t.push(ms));
                }
            }
        });
        ghz = ghz.min(clock());
        println!(
            "\n{load} ({busy} busy threads, {ghz:.1} GHz): {} rounds count, {spoiled} left out because others took too \
             much",
            rounds - spoiled
        );
        let of = |c: usize, n: usize, v: &str| {
            jobs.iter().position(|&j| j == (c, n, v)).map(|at| times[at].clone())
        };
        for (c, case) in cases.iter().enumerate() {
            for &n in case.threads {
                let bands = of(c, n, "bands").unwrap();
                let empty = of(c, n, "empty").unwrap_or_else(|| vec![0.0; bands.len()]);
                let mut work: Vec<f64> = bands.iter().zip(&empty).map(|(b, e)| b - e).collect();
                println!(
                    "{cpu} | {} {n} threads | work {} | empty {} | bands {} | whole {} | copy of the full picture {}",
                    case.name,
                    interval(work.clone()),
                    interval(empty),
                    interval(bands),
                    interval(of(c, n, "whole").unwrap()),
                    interval(of(c, n, "copy").unwrap()),
                );
                if (c, n, busy) == (0, 8, 0) {
                    let (go, open) = if zen2 { (0.13, 0.39) } else { (0.08, 0.24) };
                    let ms = median(&mut work);
                    let result = match ms {
                        _ if work.len() < rounds.div_ceil(2) => "none, too few rounds count",
                        _ if cores < 8 => "none, fewer than 8 cores",
                        _ if ms <= go => "GO ON",
                        _ if ghz < 2.0 => "none, the clock is too low and no pass",
                        _ if real < 8 => "none, 8 threads on fewer than 8 real cores and no pass",
                        _ if ms <= open => "open for PCs with slow transfers, no PR",
                        _ => "CLOSED",
                    };
                    println!("RESULT: {result} (work {ms:.3} ms, lines {go} and {open})");
                }
            }
        }
    }
}
