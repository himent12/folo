//! MEASURING ONLY, not for a merge. Fast 3x3 layers, all arms in one process. Random weights, no data.
//!   tile_blocks layers ROUNDS SHIFT     one line per layer shape
//!   tile_blocks pass ROUNDS SHIFT n|s   whole predictions of folo-n or folo-s, without boxes
//! Arms: main, copy (main again, the control), apart (a free cache line between the planes) and, with AVX-512, wide
//! (blocks of two panels) and both. Two layers add direct (no Winograd). A line gives the median of main and, for the
//! others, the median ratio to main and the rounds they won. `both/apart` is the ratio of these two. SHIFT changes the
//! order of the arms. A round in which the host or a CPU limit held us back is left out for all arms. If ROUNDS quiet
//! ones don't come together in three times as many tries, the program prints no times and ends with code 3.
use folo_core::cpu::{BLOCKS, gemm::uses_avx512, in_pool};
use folo_core::{Conv2dParams, Tensor, UnaryOp, no_grad, rng::Rng};
use folo_nn::{Module, TensorKind};
use folo_vision::NmsConfig;
use folo_vision::model::{FoloModel, ModelConfig};
use std::hint::black_box;
use std::sync::atomic::Ordering::Relaxed;
use std::time::Instant;

/// An arm and its bits in [`BLOCKS`].
type Arm = (&'static str, u8);
const DIRECT: Arm = ("direct", 4);

fn arms() -> Vec<Arm> {
    let mut arms = vec![("main", 0), ("copy", 0), ("apart", 2)];
    if uses_avx512() {
        arms.extend([("wide", 1), ("both", 3)]);
    }
    arms
}

fn choose(arm: Arm) {
    BLOCKS.store(arm.1, Relaxed);
}

fn median(v: &[f64]) -> f64 {
    let mut v = v.to_vec();
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn same_bits(a: &Tensor, b: &Tensor, what: &str) {
    let (a, b) = (a.to_vec::<f32>().unwrap(), b.to_vec::<f32>().unwrap());
    let differ = a.iter().zip(&b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
    assert!(a.len() == b.len() && differ == 0, "{what}: {differ} of {} values differ", a.len());
}

/// CPU time that other guests of the host took, CPU time that was used or taken (both in ticks), and the time in
/// microseconds for which a CPU limit of the container held us back.
fn held_back() -> [u64; 3] {
    let stat = std::fs::read_to_string("/proc/stat").unwrap();
    let t: Vec<u64> =
        stat.lines().next().unwrap().split_whitespace().skip(1).map(|v| v.parse().unwrap()).collect();
    let limit = std::fs::read_to_string("/sys/fs/cgroup/cpu.stat").unwrap_or_default();
    let limit = limit.lines().find_map(|l| l.strip_prefix("throttled_usec ")?.parse().ok());
    [t[7], t[0] + t[1] + t[2] + t[5] + t[6] + t[7], limit.unwrap_or(0)]
}

/// Times every arm once per round, each after an untimed run of its own. The order starts at another arm in every
/// round and turns round every other time. The first 3 rounds don't count, nor does one that lost more than 5% to other
/// guests or to a CPU limit. The times themselves never decide that.
fn rounds(n: usize, arms: &[Arm], shift: usize, mut run: impl FnMut() -> f64) -> Vec<Vec<f64>> {
    let len = arms.len();
    let (mut t, mut tries) = (vec![Vec::new(); len], 0);
    for r in 0..3 * n + 3 {
        let (before, start, mut now) = (held_back(), Instant::now(), vec![0.; len]);
        for j in 0..len {
            let k = (r + shift + if r % 2 == 0 { j } else { len - 1 - j }) % len;
            choose(arms[k]);
            now[k] = run();
        }
        let (after, wall) = (held_back(), start.elapsed().as_micros() as u64);
        if r < 3 {
            continue;
        }
        tries += 1;
        let [stolen, used, limited] = [0, 1, 2].map(|i| after[i] - before[i]);
        if stolen * 20 <= used && limited * 20 <= wall {
            t.iter_mut().zip(now).for_each(|(t, s)| t.push(s));
        }
        if t[0].len() == n {
            break;
        }
    }
    println!("quiet rounds: {} of {tries}", t[0].len());
    if t[0].len() < n {
        std::process::exit(3);
    }
    t
}

fn line(what: &str, unit: f64, arms: &[Arm], t: &[Vec<f64>]) {
    let simd = if uses_avx512() { "AVX-512" } else { "AVX2" };
    let mut s =
        format!("{} threads, {simd}, {what}: {:.2}", rayon::current_num_threads(), median(&t[0]) * unit);
    let mut ratio = |name: &str, a: &[f64], b: &[f64]| {
        let q: Vec<f64> = a.iter().zip(b).map(|(a, b)| a / b).collect();
        let won = q.iter().filter(|&&q| q < 1.).count();
        s += &format!(" | {name} {:.4} {won}/{}", median(&q), q.len());
    };
    for k in 1..t.len() {
        ratio(arms[k].0, &t[k], &t[0]);
    }
    let at = |name: &str| arms.iter().position(|a| a.0 == name);
    if let (Some(both), Some(apart)) = (at("both"), at("apart")) {
        ratio("both/apart", &t[both], &t[apart]);
    }
    println!("{s}");
}

fn layers(n: usize, shift: usize) {
    let p = Conv2dParams { stride: [1, 1], padding: [1, 1], dilation: [1, 1], groups: 1 };
    // With 8 threads the last one puts its products into one shared buffer, which no layer of folo-n or folo-s does.
    for (c, o, h) in [
        (32, 32, 40),
        (64, 64, 20),
        (64, 32, 40),
        (32, 64, 40),
        (64, 64, 80),
        (128, 128, 40),
        (192, 192, 20),
        (24, 32, 40),
        (24, 32, 20),
        (512, 16, 20),
    ] {
        let mut rng = Rng::seed(3);
        let x = Tensor::randn([1, c, h, h], 0., 1., &mut rng);
        let w = Tensor::randn([o, c, 3, 3], 0., 0.1, &mut rng);
        let b = Tensor::randn([o], 0., 0.1, &mut rng);
        let conv = || x.conv2d_act(&w, Some(&b), &p, Some(UnaryOp::Silu)).unwrap();
        let mut arms = arms();
        choose(arms[0]);
        let main = conv();
        let s = Instant::now();
        (0..20).for_each(|_| drop(black_box(conv())));
        let calls = ((20. * 1.5e-3 / s.elapsed().as_secs_f64()) as usize).clamp(4, 200);
        for &arm in &arms[2..] {
            choose(arm);
            same_bits(&conv(), &main, &format!("{} {c}->{o} at {h}", arm.0));
        }
        if c == o && c <= 64 && h <= 40 {
            arms.push(DIRECT);
        }
        let t = rounds(n, &arms, shift, || {
            drop(black_box(conv()));
            let s = Instant::now();
            (0..calls).for_each(|_| drop(black_box(conv())));
            s.elapsed().as_secs_f64() / calls as f64
        });
        line(&format!("{c}->{o} at {h}, us"), 1e6, &arms, &t);
    }
}

/// A fused model with random weights whose class scores are below every threshold.
fn build(size: &str) -> FoloModel {
    let mut rng = Rng::seed(0);
    let mut c = ModelConfig::new(size, 80).unwrap();
    c.compact_box = size == "n";
    c.bn_momentum = 0.999;
    let mut m = FoloModel::with_rng(c, &mut rng).unwrap();
    m.train();
    m.forward(&Tensor::rand_uniform([2, 3, 320, 320], 0., 1., &mut Rng::seed(9))).unwrap();
    m.eval();
    m.fuse().unwrap();
    let _g = no_grad();
    let mut left = 3;
    for t in m.named_tensors().iter().filter(|t| t.kind == TensorKind::Parameter) {
        if t.name.starts_with("head.cls.") && t.name.ends_with(".out.bias") {
            let low: Vec<f32> = t.tensor.to_vec::<f32>().unwrap().iter().map(|v| v - 1000.).collect();
            t.tensor.copy_from(&Tensor::from_vec(low, t.tensor.dims().to_vec()).unwrap()).unwrap();
            left -= 1;
        }
    }
    assert_eq!(left, 0, "class output layers");
    m
}

fn pass(n: usize, shift: usize, size: &str) {
    let x = Tensor::rand_uniform([1, 3, 640, 640], 0., 1., &mut Rng::seed(1));
    let nms = NmsConfig::default();
    let m = build(size);
    let _g = no_grad();
    let arms = arms();
    let raw = |arm: Arm| {
        choose(arm);
        m.forward(&x).unwrap()
    };
    let main = raw(arms[0]);
    for &arm in &arms[2..] {
        let new = raw(arm);
        same_bits(&new.cls_raw, &main.cls_raw, &format!("{} class output", arm.0));
        same_bits(&new.box_raw, &main.box_raw, &format!("{} box output", arm.0));
    }
    let predict = || m.finish_candidates(&m.predict_candidates(&x, &nms).unwrap()[0], &nms).len();
    assert_eq!(predict(), 0, "boxes");
    let t = rounds(n, &arms, shift, || {
        black_box(predict());
        let s = Instant::now();
        black_box(predict());
        s.elapsed().as_secs_f64()
    });
    line(&format!("folo-{size}, ms"), 1e3, &arms, &t);
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let [n, shift] = [1, 2].map(|i| a[i].parse::<usize>().unwrap());
    if a[0] == "pass" {
        return in_pool(move || pass(n, shift, &a[3]));
    }
    in_pool(move || {
        let _g = no_grad();
        layers(n, shift)
    });
}
