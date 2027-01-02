//! Raw pixel ingestion bench: borrowed views vs owned images (`cargo bench -p folo-vision --bench ingest`).
//! Env: `FOLO_BENCH_ITERS`, `FOLO_BENCH_BATCH`, `FOLO_BENCH_SIZES`, `FOLO_BENCH_GPU=1`, `FOLO_BENCH_E2E=0`.

mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

use common::{env, env_flag, env_list, gpu_banner, gpu_init, median, mib, ms, rgb_to_rgba, synth_image};
use folo_core::backend::synchronize;
use folo_data::Image;
use folo_vision::model::{FoloModel, ModelConfig};
use folo_vision::predict::{ImageView, PredictConfig, Predictor};

struct Counting;
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

// SAFETY: forwards to the system allocator and only counts.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        PEAK.fetch_max(LIVE.fetch_add(layout.size(), Relaxed) + layout.size(), Relaxed);
        // SAFETY: the caller's contract is that of `System`.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size(), Relaxed);
        // SAFETY: the caller's contract is that of `System`.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOC: Counting = Counting;

const VARIANTS: [&str; 4] = ["image", "copy", "reuse", "view"];

struct Frame {
    img: Image,
    raw: Vec<u8>,
    channels: usize,
}

impl Frame {
    fn new(w: u32, h: u32, channels: usize) -> Self {
        let img = synth_image(w, h, 1);
        let raw = if channels == 3 { img.data.clone() } else { rgb_to_rgba(&img) };
        Frame { img, raw, channels }
    }
    fn copy_into(&self, out: &mut [u8]) {
        if self.channels == 3 {
            out.copy_from_slice(&self.raw)
        } else {
            folo_data::rgba_to_rgb(&self.raw, out)
        }
    }
    fn copied(&self) -> Image {
        let data = if self.channels == 3 {
            self.raw.clone()
        } else {
            let mut data = vec![0; self.img.data.len()];
            self.copy_into(&mut data);
            data
        };
        Image { data, ..self.img }
    }
    fn view(&self) -> ImageView<'_> {
        let (w, h) = (self.img.width, self.img.height);
        if self.channels == 3 { ImageView::rgb(w, h, &self.raw) } else { ImageView::rgba(w, h, &self.raw) }
            .expect("view")
    }
}

fn run(p: &Predictor, frame: &Frame, batch: usize, iters: usize, e2e: bool) {
    let images = vec![frame.img.clone(); batch];
    let mut kept = images.clone();
    let owned = |imgs: &[Image]| {
        if e2e {
            black_box(p.predict_batch(imgs).expect("predict"));
        } else {
            black_box(p.prepare(imgs, true).expect("prepare"));
        }
    };
    let mut call = |variant: usize| match VARIANTS[variant] {
        "image" => owned(&images),
        "copy" => owned(&(0..batch).map(|_| frame.copied()).collect::<Vec<_>>()),
        "reuse" => {
            kept.iter_mut().for_each(|img| frame.copy_into(&mut img.data));
            owned(&kept);
        }
        _ => {
            let views = vec![frame.view(); batch];
            if e2e {
                black_box(p.predict_batch_views(&views).expect("predict"));
            } else {
                black_box(p.prepare_views(&views, true).expect("prepare"));
            }
        }
    };
    let sync = || {
        if !p.device().is_cpu() {
            synchronize(p.device()).expect("sync");
        }
    };
    let (mut times, mut peaks) = ([const { Vec::new() }; 4], [0; 4]);
    for i in 0..iters + 5 {
        for k in 0..4 {
            let v = (i + k) % 4;
            sync();
            let live = LIVE.load(Relaxed);
            PEAK.store(live, Relaxed);
            let t = Instant::now();
            call(v);
            sync();
            let elapsed = ms(t.elapsed());
            if i >= 5 {
                times[v].push(elapsed);
                peaks[v] = peaks[v].max(PEAK.load(Relaxed) - live);
            }
        }
    }
    let ratio =
        |a: usize| median(&mut times[a].iter().zip(&times[3]).map(|(a, b)| a / b).collect::<Vec<_>>());
    let (r1, r2) = (ratio(1), ratio(2));
    print!(
        "{:<8} {:>9} x{batch} {:<4}",
        if e2e { "predict" } else { "prepare" },
        format!("{}x{}", frame.img.width, frame.img.height),
        if frame.channels == 3 { "rgb" } else { "rgba" }
    );
    for v in 0..4 {
        print!("  {} {:>7.3} ms {:>5.1} MiB", VARIANTS[v], median(&mut times[v]), mib(peaks[v] as u64));
    }
    println!("  copy/view {r1:.2}x  reuse/view {r2:.2}x");
}

fn main() {
    let (iters, batch) = (env("FOLO_BENCH_ITERS", 60usize), env("FOLO_BENCH_BATCH", 1usize));
    let mut model = FoloModel::new(ModelConfig::new("n", 80).expect("config")).expect("model");
    if env_flag("FOLO_BENCH_GPU") {
        let Some((dev, ctx)) = gpu_init("ingest") else { return };
        gpu_banner("ingest", &ctx);
        model.to_device(dev).expect("to_device");
    }
    let p = Predictor::new(model, PredictConfig::default()).expect("predictor");
    println!("ingest on {}, {} threads, {iters} iters, medians", p.device(), rayon::current_num_threads());
    for size in env_list("FOLO_BENCH_SIZES", "640x480,800x600,1920x1080,2000x1125,3840x2160") {
        let (w, h) = size.split_once('x').expect("WxH");
        for channels in [3, 4] {
            let frame = Frame::new(w.parse().expect("width"), h.parse().expect("height"), channels);
            run(&p, &frame, batch, iters, false);
            if env("FOLO_BENCH_E2E", 1) == 1 {
                run(&p, &frame, batch, iters.div_ceil(3), true);
            }
        }
    }
}
