//! Shared benchmark utilities: env parsing, timing/statistics, GPU setup, image loading, and calibrated models.
#![allow(dead_code)]

use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::time::{Duration, Instant};

use folo_core::backend::synchronize;
use folo_core::rng::Rng as CoreRng;
use folo_core::{Device, Tensor, no_grad};
use folo_data::Image;
use folo_gpu::GpuContext;
use folo_vision::Xyxy;
use folo_vision::loss::ImageTargets;
use folo_vision::model::quant::{self, Calibration, Method, SensitivityPolicy};
use folo_vision::model::v2::{FoloV2Config, FoloV2Model};
use folo_vision::model::{FoloModel, ImageCandidates, LAYER_NAMES, ModelConfig};
use folo_vision::nms::Detection;
use folo_vision::predict::{Precision, f16_unavailable};

/// SplitMix64 RNG for deterministic synthetic benchmark inputs.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    pub fn f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
    pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.f32()
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
    pub fn bbox(&mut self, size: f32, min_side: f32, max_side: f32) -> Xyxy {
        let (w, h) = (self.range(min_side, max_side), self.range(min_side, max_side));
        let (x, y) = (self.range(0.0, size - w), self.range(0.0, size - h));
        Xyxy::new(x, y, x + w, y + h)
    }
    pub fn jitter(&mut self, b: &Xyxy, frac: f32) -> Xyxy {
        let (w, h) = (b.width(), b.height());
        Xyxy::new(
            b.x1 + self.range(-frac, frac) * w,
            b.y1 + self.range(-frac, frac) * h,
            b.x2 + self.range(-frac, frac) * w,
            b.y2 + self.range(-frac, frac) * h,
        )
    }
    pub fn targets(
        &mut self,
        b: usize,
        gts: usize,
        nc: usize,
        size: f32,
        min_side: f32,
        max_side: f32,
    ) -> Vec<ImageTargets> {
        (0..b)
            .map(|_| ImageTargets {
                boxes: (0..gts).map(|_| self.bbox(size, min_side, max_side)).collect(),
                labels: (0..gts).map(|_| self.below(nc) as u32).collect(),
                weights: None,
            })
            .collect()
    }
}

pub fn env<T: FromStr>(name: &str, default: T) -> T {
    std::env::var(name).ok().and_then(|s| s.parse().ok()).unwrap_or(default)
}

pub fn env_opt<T: FromStr>(name: &str) -> Option<T> {
    std::env::var(name).ok().and_then(|s| s.parse().ok())
}

pub fn env_str(name: &str, default: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| default.into())
}

pub fn env_strict<T: FromStr>(name: &str, default: &str) -> T
where
    T::Err: std::fmt::Debug,
{
    env_str(name, default).parse().expect(name)
}

pub fn env_list(name: &str, default: &str) -> Vec<String> {
    env_str(name, default).split(',').map(str::trim).filter(|s| !s.is_empty()).map(str::to_string).collect()
}

pub fn env_parsed_list<T: FromStr>(name: &str, default: &str) -> Vec<T>
where
    T::Err: std::fmt::Debug,
{
    env_list(name, default).iter().map(|s| s.parse().expect(name)).collect()
}

pub fn env_flag(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| v != "0" && !v.is_empty())
}

pub fn env_weights_images(skip_msg: &str) -> Option<(String, String)> {
    match (env_opt::<String>("FOLO_BENCH_WEIGHTS"), env_opt::<String>("FOLO_BENCH_IMAGES")) {
        (Some(w), Some(d)) => Some((w, d)),
        _ => {
            println!("{skip_msg}");
            None
        }
    }
}

pub fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

pub fn mib(b: u64) -> f64 {
    b as f64 / (1 << 20) as f64
}

pub struct Stats {
    pub median: f64,
    pub p90: f64,
    pub min: f64,
}

pub fn stats_dur(t: Vec<Duration>) -> Stats {
    stats_f64(&mut t.into_iter().map(ms).collect::<Vec<_>>())
}

pub fn stats_f64(v: &mut [f64]) -> Stats {
    v.sort_by(f64::total_cmp);
    Stats { median: v[v.len() / 2], p90: v[(v.len() * 9 / 10).min(v.len() - 1)], min: v[0] }
}

pub fn median(v: &mut [f64]) -> f64 {
    if v.is_empty() { 0.0 } else { pct(v, 0.5) }
}

pub fn pct(v: &mut [f64], p: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(f64::total_cmp);
    v[((v.len() as f64 * p) as usize).min(v.len() - 1)]
}

pub fn pct_ref(v: &[f64], p: f64) -> f64 {
    pct(&mut v.to_vec(), p)
}

pub fn quantile_usize(v: &mut [usize], q: f64) -> usize {
    v.sort_unstable();
    v[((v.len() as f64 * q) as usize).min(v.len() - 1)]
}

pub fn range_summary(v: &[f64]) -> String {
    if v.is_empty() {
        return "NaN (inf-0.000)".into();
    }
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    format!("{:.3} ({:.3}-{:.3})", s[s.len() / 2], s[0], s[s.len() - 1])
}

pub fn time_ms<T>(warm: usize, iters: usize, mut f: impl FnMut() -> T) -> Stats {
    for _ in 0..warm {
        black_box(f());
    }
    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let r = black_box(f());
        times.push(ms(t0.elapsed()));
        drop(r);
    }
    stats_f64(&mut times)
}

pub fn time_ms_last<T>(warm: usize, iters: usize, mut f: impl FnMut() -> T) -> (Stats, T) {
    for _ in 0..warm {
        black_box(f());
    }
    let mut times = Vec::with_capacity(iters);
    let mut last = None;
    for _ in 0..iters {
        drop(last.take());
        let t0 = Instant::now();
        let r = black_box(f());
        times.push(ms(t0.elapsed()));
        last = Some(r);
    }
    (stats_f64(&mut times), last.expect("iters >= 1"))
}

pub fn bench_med_min<T>(name: &str, iters: usize, f: impl FnMut() -> T) {
    let s = time_ms(1, iters, f);
    println!("{name:<52} median {:>9.3} ms   min {:>9.3} ms   ({iters} iters)", s.median, s.min);
}

pub fn bench_med_p90_min<T>(name: &str, iters: usize, f: impl FnMut() -> T) {
    let s = time_ms(3, iters, f);
    println!(
        "{name:<44} median {:>8.2} ms   p90 {:>8.2} ms   min {:>8.2} ms   ({iters} iters)",
        s.median, s.p90, s.min
    );
}

pub fn gpu_init(what: &str) -> Option<(Device, GpuContext)> {
    let dev = match folo_gpu::init() {
        Ok(d) => d,
        Err(e) => {
            println!("no GPU adapter ({e}); nothing to {what}");
            return None;
        }
    };
    Some((dev, GpuContext::shared().expect("context")))
}

pub fn parse_precisions(default: &str) -> Vec<(String, Precision, bool)> {
    env_list("FOLO_BENCH_PRECISION", default)
        .into_iter()
        .map(|s| {
            let (p, tc) = match s.as_str() {
                "f16tc" => (Precision::F16, true),
                p => (p.parse().expect("FOLO_BENCH_PRECISION: f32, f16 and / or f16tc"), false),
            };
            (s, p, tc)
        })
        .collect()
}

pub fn prec_label(prec: Precision, tc: bool) -> String {
    if tc { format!("{prec}, tensor cores") } else { prec.to_string() }
}

pub fn gpu_prec_ready(dev: Device, ctx: &GpuContext, tag: &str, prec: Precision, tc: bool) -> bool {
    if prec == Precision::F16
        && let Some(why) = f16_unavailable(dev)
    {
        println!("{tag}f16: skipped ({why})");
        return false;
    }
    if tc && !ctx.caps().coop_f16 {
        println!("{tag}f16 on tensor cores: skipped ({})", ctx.tensor_cores_status());
        return false;
    }
    true
}

pub fn gpu_fused_model(scale: &str, dev: Device, prec: Precision) -> FoloModel {
    let mut model = FoloModel::new(ModelConfig::new(scale, 80).expect("config")).expect("model");
    model.to_device(dev).expect("to_device");
    model.fuse().expect("fuse");
    model.to_dtype(prec.dtype()).expect("to_dtype");
    model
}

pub fn gpu_rand_input(batch: usize, dev: Device, prec: Precision, rng: &mut CoreRng) -> Tensor {
    Tensor::rand_uniform([batch, 3, 640, 640], 0.0, 1.0, rng)
        .to_device(dev)
        .expect("upload")
        .to_dtype(prec.dtype())
        .expect("dtype")
}

pub fn gpu_latency(dev: Device, warm: usize, warm_dur: Duration, iters: usize, mut f: impl FnMut()) -> Stats {
    let t = Instant::now();
    let mut n = 0;
    while n < warm || t.elapsed() < warm_dur {
        f();
        synchronize(dev).expect("sync");
        n += 1;
    }
    stats_dur(
        (0..iters)
            .map(|_| {
                let t = Instant::now();
                f();
                synchronize(dev).expect("sync");
                t.elapsed()
            })
            .collect(),
    )
}

pub fn gpu_warmup(dev: Device, n: usize, mut f: impl FnMut()) {
    for _ in 0..n {
        f();
        synchronize(dev).expect("sync");
    }
}

pub fn gpu_timed_call(dev: Device, ctx: &GpuContext, mut f: impl FnMut()) -> (f64, f64, f64) {
    let t0 = Instant::now();
    f();
    let t1 = Instant::now();
    ctx.flush();
    let t2 = Instant::now();
    synchronize(dev).expect("sync");
    let t3 = Instant::now();
    (ms(t1 - t0), ms(t2 - t1), ms(t3 - t2))
}

pub fn gpu_calls(dev: Device, warm: usize, iters: usize, mut f: impl FnMut()) -> Vec<f64> {
    gpu_warmup(dev, warm, &mut f);
    (0..iters)
        .map(|_| {
            let t = Instant::now();
            f();
            synchronize(dev).expect("sync");
            ms(t.elapsed())
        })
        .collect()
}

pub fn gpu_throughput(dev: Device, warm: usize, iters: usize, mut f: impl FnMut()) -> f64 {
    for _ in 0..warm {
        f();
    }
    synchronize(dev).expect("sync");
    let t = Instant::now();
    for _ in 0..iters {
        f();
    }
    synchronize(dev).expect("sync");
    ms(t.elapsed()) / iters as f64
}

pub fn rand_image(rng: &mut CoreRng, w: u32, h: u32) -> Image {
    let data = (0..w * h * 3).map(|_| (rng.uniform(0.0, 256.0) as u32).min(255) as u8).collect();
    Image::from_raw(w, h, data).expect("image")
}

pub fn synth_image(w: u32, h: u32, seed: u64) -> Image {
    rand_image(&mut CoreRng::seed(seed), w, h)
}

pub fn list_image_paths(dir: impl AsRef<Path>, cap: usize) -> Vec<PathBuf> {
    let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
        .expect("FOLO_BENCH_IMAGES")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.extension().is_some_and(|e| {
                e.eq_ignore_ascii_case("jpg")
                    || e.eq_ignore_ascii_case("jpeg")
                    || e.eq_ignore_ascii_case("png")
            })
        })
        .collect();
    paths.sort();
    paths.truncate(cap);
    paths
}

pub fn load_images(dir: impl AsRef<Path>, cap: usize) -> Vec<Image> {
    list_image_paths(dir, cap).iter().map(|p| folo_data::read_image(p).expect("image")).collect()
}

pub fn resize_all(imgs: &[Image], w: u32, h: u32) -> Vec<Image> {
    imgs.iter().map(|i| folo_data::resize::resize(i, w, h)).collect()
}

pub fn det_bits(d: &[Detection]) -> Vec<[u32; 6]> {
    d.iter()
        .map(|d| {
            let b = d.bbox;
            [d.class, d.score.to_bits(), b.x1.to_bits(), b.y1.to_bits(), b.x2.to_bits(), b.y2.to_bits()]
        })
        .collect()
}

pub fn cand_bits(c: &ImageCandidates) -> (Vec<[u32; 7]>, Option<Vec<[u32; 4]>>) {
    let cands = c
        .cands
        .iter()
        .map(|c| {
            let [x1, y1, x2, y2] = c.bbox.to_array().map(f32::to_bits);
            [c.anchor, c.class, c.score.to_bits(), x1, y1, x2, y2]
        })
        .collect();
    (cands, c.precisions.as_ref().map(|p| p.iter().map(|q| q.map(f32::to_bits)).collect()))
}

fn warmup_x() -> Tensor {
    Tensor::rand_uniform([1, 3, 640, 640], 0.0, 1.0, &mut CoreRng::seed(2))
}

pub fn build_fused_v1_n() -> (FoloModel, Tensor) {
    let c = ModelConfig { bn_momentum: 0.999, ..ModelConfig::new("n", 80).expect("config") };
    let (mut m, x_cal) = (FoloModel::with_rng(c, &mut CoreRng::seed(1)).expect("model"), warmup_x());
    let _ = {
        let _g = no_grad();
        m.forward(&x_cal).expect("warmup")
    };
    m.fuse().expect("fuse");
    (m, x_cal)
}

pub fn calibrate_v1_n() -> (FoloModel, Calibration) {
    let (m, x_cal) = build_fused_v1_n();
    let cal = quant::calibrate(&m, || std::iter::once(Ok(x_cal.clone())), Method::Percentile { p: 1e-4 })
        .expect("cal")
        .with_sensitivity_f32(&m, SensitivityPolicy::default())
        .expect("sens");
    (m, cal)
}

pub fn build_fused_v2_n() -> (FoloV2Model, Tensor) {
    let c = FoloV2Config { bn_momentum: 0.999, ..FoloV2Config::new("n", 80).expect("v2 cfg") };
    let (mut m, x_cal) = (FoloV2Model::with_rng(c, &mut CoreRng::seed(1)).expect("v2 model"), warmup_x());
    let _ = {
        let _g = no_grad();
        m.forward(&x_cal).expect("v2 warmup")
    };
    m.fuse().expect("v2 fuse");
    (m, x_cal)
}

pub fn calibrate_v2_n() -> (FoloV2Model, Calibration) {
    let (m, x_cal) = build_fused_v2_n();
    let cal = quant::calibrate_v2(&m, || std::iter::once(Ok(x_cal.clone())), Method::Percentile { p: 1e-4 })
        .expect("v2 cal")
        .with_sensitivity_f32_v2(&m, SensitivityPolicy::default())
        .expect("v2 sens");
    (m, cal)
}

pub fn layer_times(model: &FoloModel, x: &Tensor, warm: usize, iters: usize, with_min: bool) {
    let n = LAYER_NAMES.len();
    let mut t: Vec<Vec<f64>> = vec![Vec::with_capacity(iters); n];
    for step in 0..warm + iters {
        let mut last = Instant::now();
        let mut seen = 0;
        let out = model.forward_traced(x, &mut |i, _| {
            let now = Instant::now();
            if step >= warm {
                t[i].push(ms(now - last));
            }
            last = now;
            seen = i;
        });
        black_box(out.expect("forward"));
        if step >= warm {
            t[n - 1].push(ms(last.elapsed()));
            assert!(seen < n - 1);
        }
    }
    if !with_min {
        println!("per-layer median (fused, 640, b1):");
    }
    let (mut sum_min, mut sum_med) = (0.0, 0.0);
    for (i, v) in t.iter_mut().enumerate().filter(|(_, v)| !with_min || !v.is_empty()) {
        let med = median(v);
        sum_med += med;
        if with_min {
            sum_min += v[0];
            let name = if LAYER_NAMES[i].is_empty() { "(upsample / concat)" } else { LAYER_NAMES[i] };
            println!("  layer {i:>2} {name:<22} min {:>6.3} ms   median {med:>6.3} ms", v[0]);
        } else {
            let name = if LAYER_NAMES[i].is_empty() { "(upsample/concat)" } else { LAYER_NAMES[i] };
            println!("  {i:>2} {name:<18} {med:>7.2} ms");
        }
    }
    if with_min {
        println!("  layers total                    min {sum_min:>6.3} ms   median {sum_med:>6.3} ms");
    } else {
        println!("  sum of medians       {sum_med:>7.2} ms");
    }
}
