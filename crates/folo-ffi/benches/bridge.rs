//! What the C ABI adds around the predictor: image ingest, option parsing, result marshalling, tracking and file decoding.
//!
//! Run with `cargo bench -p folo-ffi --bench bridge` (`FOLO_BENCH_ONLY=frames,callers,results,tracker,files`,
//! `FOLO_BENCH_WEIGHTS`, `FOLO_BENCH_DEVICE=cpu`, `FOLO_BENCH_PRECISION=f32`, `FOLO_BENCH_IMGSZ=640`,
//! `FOLO_BENCH_ITERS=40`, `FOLO_BENCH_BATCHES=1,4,8,16`, `FOLO_BENCH_SIZES=1920x1080,3840x2160`,
//! `FOLO_BENCH_PRESET=balanced`, `FOLO_BENCH_CONF=0.25`). Without weights it writes a small random `folo-n`.
//!
//! - `frames`: whole calls on caller pixels. The settings above apply here.
//! - `callers`: the same calls from two threads on one detector, as in a pipeline with a frame in flight. It shows what
//!   a call does while it holds the detector.
//! - `results`: a 160 px model input, so that options and result JSON are a visible share of the call.
//! - `tracker`: `folo_tracker_update` plus its free, with every object moving and matched each frame.
//! - `files`: JPEG batches from disk into a 64 px model input, so reading and decoding dominate.
//!
//! A single-image row splits each call with the predictor's own [`FoloTiming`](folo_ffi::FoloTiming): `bridge` is the
//! wall time minus `timing.total_ms` of the same call, so a noisy forward pass cancels out. `input` adds the
//! predictor's preprocessing: everything from caller pixels to the network input. Batched CPU forwards
//! overlap, so batch rows report wall time only. Use a small `FOLO_BENCH_IMGSZ` there to expose the ingest cost.
//!
//! Every batch item has its own source buffer, as frames from several cameras would. All of them hold the same
//! picture, and each call reads the same buffers again, so a source that fits the CPU cache stays warm.

use std::ffi::CString;
use std::path::{Path, PathBuf};
use std::ptr;
use std::time::Instant;

use folo_ffi::{
    FoloDetection, FoloDetector, FoloImageView, FoloPixelFormat, folo_batch_prediction_free,
    folo_detector_free, folo_detector_info_json, folo_detector_load, folo_detector_predict_batch_files,
    folo_detector_predict_batch_rgb, folo_detector_predict_image, folo_last_error, folo_prediction_free,
    folo_string_free, folo_track_list_free, folo_tracker_free, folo_tracker_new, folo_tracker_update,
};
use folo_nn::Module;
use folo_test_support::TestDir;
use folo_vision::model::{FoloModel, ModelConfig};

fn env(name: &str, default: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| default.into())
}

fn check(status: i32) {
    if status != 0 {
        // SAFETY: A failed call leaves a NUL-terminated message on this thread.
        let msg = unsafe { std::ffi::CStr::from_ptr(folo_last_error()) };
        panic!("FFI call failed ({status}): {}", msg.to_string_lossy());
    }
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// One source frame: pixels plus the layout that describes them.
struct Frame {
    label: &'static str,
    data: Vec<u8>,
    size: [u32; 2],
    format: FoloPixelFormat,
    stride: usize,
}

impl Frame {
    fn new(label: &'static str, size: [u32; 2], format: FoloPixelFormat, pad: usize) -> Self {
        let img = folo_vision::preset::synthetic_probe_image(size[0], size[1]);
        let channels = (format.code() & 0xff) as usize;
        let bgr = matches!(format, FoloPixelFormat::Bgr24 | FoloPixelFormat::Bgra32);
        let row = size[0] as usize * channels;
        let stride = row + pad;
        let mut data = vec![255u8; stride * size[1] as usize];
        for (dst, src) in data.chunks_exact_mut(stride).zip(img.data.chunks_exact(size[0] as usize * 3)) {
            for (d, &[r, g, b]) in dst[..row].chunks_exact_mut(channels).zip(src.as_chunks::<3>().0) {
                d[..3].copy_from_slice(&if bgr { [b, g, r] } else { [r, g, b] });
            }
        }
        Self { label, data, size, format, stride: if pad == 0 { 0 } else { stride } }
    }

    /// The view of `data`, a copy of this frame's pixels.
    fn view(&self, data: &[u8]) -> FoloImageView {
        FoloImageView {
            data: data.as_ptr(),
            data_len: data.len(),
            width: self.size[0],
            height: self.size[1],
            channels: self.format.code(),
            stride_bytes: self.stride,
        }
    }
}

/// `(wall, bridge, input, detections)` of one single-image call.
fn single(det: *const FoloDetector, view: &FoloImageView, opts: &CString) -> (f64, f64, f64, usize) {
    let mut out = ptr::null_mut();
    let t = Instant::now();
    // SAFETY: The handle, view, options and output slot all live through the call.
    check(unsafe { folo_detector_predict_image(det, view, opts.as_ptr(), &mut out) });
    // SAFETY: The call succeeded, so `out` owns one prediction until it is freed once below.
    let (timing, n) = unsafe { ((*out).timing, (*out).num_detections) };
    unsafe { folo_prediction_free(out) };
    let wall = t.elapsed().as_secs_f64() * 1e3;
    let bridge = wall - timing.total_ms;
    (wall, bridge, bridge + timing.preprocess_ms, n)
}

fn batch(det: *const FoloDetector, views: &[FoloImageView], opts: &CString) -> f64 {
    let mut out = ptr::null_mut();
    let t = Instant::now();
    // SAFETY: The handle, views, options and output slot all live through the call.
    check(unsafe {
        folo_detector_predict_batch_rgb(det, views.as_ptr(), views.len(), opts.as_ptr(), &mut out)
    });
    // SAFETY: The batch is freed exactly once.
    unsafe { folo_batch_prediction_free(out) };
    t.elapsed().as_secs_f64() * 1e3
}

fn weights(dir: &TestDir) -> PathBuf {
    if let Ok(path) = std::env::var("FOLO_BENCH_WEIGHTS") {
        return path.into();
    }
    let path = dir.join("folo-n.folo");
    let model = FoloModel::new(ModelConfig::new("n", 80).expect("config")).expect("model");
    model.eval();
    model.save(&path).expect("save weights");
    path
}

fn load(path: &Path, opts: &str) -> *mut FoloDetector {
    let (path, opts) =
        (CString::new(path.to_str().expect("UTF-8 path")).unwrap(), CString::new(opts).unwrap());
    let mut det = ptr::null_mut();
    // SAFETY: Both strings and the output slot live through the call.
    check(unsafe { folo_detector_load(path.as_ptr(), opts.as_ptr(), &mut det) });
    det
}

/// What the detector runs on, which can differ from the request (`auto`, or a precision the device lacks).
fn resolved(det: *const FoloDetector) -> String {
    let mut json = ptr::null_mut();
    // SAFETY: The handle is live, and `json` receives one string that is freed once below.
    check(unsafe { folo_detector_info_json(det, &mut json) });
    let text = unsafe { std::ffi::CStr::from_ptr(json) }.to_string_lossy().into_owned();
    unsafe { folo_string_free(json) };
    let info: serde_json::Value = serde_json::from_str(&text).expect("detector info");
    let field = |name: &str| info[name].as_str().unwrap_or("none").to_string();
    format!("{} (adapter {}) at {}", field("device"), field("adapter"), field("precision"))
}

/// Options and result marshalling around a small forward pass, from no detections to the default 300.
fn results(det: *const FoloDetector, iters: usize) {
    let frame = Frame::new("160x160 rgb", [160, 160], FoloPixelFormat::Rgb24, 0);
    let views = vec![frame.view(&frame.data); 16];
    for max_det in [0, 30, 300] {
        // No suppression and no threshold, so the random model fills `max_det`.
        let (conf, max_det) = if max_det == 0 { (1.0, 1) } else { (0.0, max_det) };
        let opts = format!(
            r#"{{"preset":"fast","conf":{conf},"iou":1.0,"imgsz":160,"max_det":{max_det},"conf_inclusive":true}}"#
        );
        let opts = CString::new(opts).unwrap();
        let (mut bridge, mut wall, mut dets) = (Vec::new(), Vec::new(), 0);
        for i in 0..iters * 10 + 10 {
            let (_, b, _, d) = single(det, &views[0], &opts);
            if i >= 10 {
                bridge.push(b * 1e3);
                dets = d;
            }
        }
        for i in 0..iters + 4 {
            let w = batch(det, &views, &opts);
            if i >= 4 {
                wall.push(w);
            }
        }
        println!(
            "results {dets:>3} det   b1 bridge {:>7.2} us (min {:>7.2})   b16 wall {:>7.3} ms (min {:>7.3})",
            median(&mut bridge),
            bridge[0],
            median(&mut wall),
            wall[0]
        );
    }
}

fn tracker(iters: usize) {
    const CALLS: usize = 50;
    for n in [0usize, 1, 8, 32, 128, 300] {
        let mut trk = ptr::null_mut();
        // SAFETY: NULL options select the defaults, and the output slot is writable.
        check(unsafe { folo_tracker_new(ptr::null(), &mut trk) });
        let mut objects: Vec<_> = (0..n)
            .map(|i| {
                let (x, y) = ((i % 20) as f32 * 90.3, (i / 20) as f32 * 70.7);
                let score = 0.95 - i as f32 * 1e-3;
                FoloDetection { x1: x, y1: y, x2: x + 61.7, y2: y + 43.1, score, class_id: (i % 7) as u32 }
            })
            .collect();
        let mut times = Vec::new();
        for i in 0..iters * 4 + 4 {
            let t = Instant::now();
            for _ in 0..CALLS {
                for d in &mut objects {
                    (d.x1, d.x2) = (d.x1 + 0.37, d.x2 + 0.37);
                }
                let mut out = ptr::null_mut();
                // SAFETY: The tracker, detections and output slot live through the call; the list is freed once.
                unsafe {
                    check(folo_tracker_update(trk, objects.as_ptr(), n, &mut out));
                    assert_eq!((*out).count, n);
                    folo_track_list_free(out);
                }
            }
            if i >= 4 {
                times.push(t.elapsed().as_secs_f64() * 1e6 / CALLS as f64);
            }
        }
        // SAFETY: The handle came from a successful call and is freed once.
        unsafe { folo_tracker_free(trk) };
        println!("tracker {n:>3} objects   {:>8.3} us/update (min {:>8.3})", median(&mut times), times[0]);
    }
}

fn files(det: *const FoloDetector, dir: &TestDir, iters: usize) {
    let opts = CString::new(r#"{"preset":"fast","imgsz":64,"conf":0.9}"#).unwrap();
    for (label, [w, h]) in [
        ("640x480", [640, 480]),
        ("1280x720", [1280, 720]),
        ("1920x1080", [1920, 1080]),
        ("3840x2160", [3840, 2160]),
    ] {
        let mut img = folo_vision::preset::synthetic_probe_image(w, h);
        // Sensor-like noise, for the bits per pixel of a photo.
        let mut seed = 7u32;
        for v in &mut img.data {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *v = v.saturating_add((seed >> 28) as u8);
        }
        let jpeg = folo_data::encode(&img, folo_data::ImageFormat::Jpeg(85)).expect("encode");
        let batches: &[usize] = if w > 2000 { &[1, 2, 3, 8] } else { &[1, 2, 3, 8, 32] };
        let paths: Vec<_> = (0..batches[batches.len() - 1])
            .map(|i| {
                let path = dir.join(format!("{label}-{i}.jpg"));
                std::fs::write(&path, &jpeg).expect("write");
                CString::new(path.to_str().expect("UTF-8 path")).unwrap()
            })
            .collect();
        let ptrs: Vec<_> = paths.iter().map(|p| p.as_ptr()).collect();
        for &n in batches {
            let mut wall = Vec::new();
            for i in 0..iters.div_ceil(4) + 2 {
                let mut out = ptr::null_mut();
                let t = Instant::now();
                // SAFETY: The handle, paths, options and output slot live through the call; the batch is freed once.
                unsafe {
                    check(folo_detector_predict_batch_files(det, ptrs.as_ptr(), n, opts.as_ptr(), &mut out));
                    folo_batch_prediction_free(out);
                }
                if i >= 2 {
                    wall.push(t.elapsed().as_secs_f64() * 1e3);
                }
            }
            println!(
                "files b{n:<2} {label:<9} ({:>4} KiB)   wall {:>7.2} ms (min {:>7.2})",
                jpeg.len() >> 10,
                median(&mut wall),
                wall[0]
            );
        }
    }
}

/// The predict options and the source frames that `FOLO_BENCH_*` selects.
fn frame_cases() -> (CString, Vec<Frame>) {
    let conf: f32 = env("FOLO_BENCH_CONF", "0.25").parse().expect("FOLO_BENCH_CONF");
    let preset = env("FOLO_BENCH_PRESET", "balanced");
    let opts = CString::new(format!(r#"{{"preset":"{preset}","conf":{conf}}}"#)).unwrap();
    use FoloPixelFormat::{Bgr24, Bgra32, Rgb24, Rgba32};
    let mut frames = vec![
        Frame::new("640x640 rgb", [640, 640], Rgb24, 0),
        Frame::new("640x640 bgr", [640, 640], Bgr24, 0),
        Frame::new("1280x720 rgb", [1280, 720], Rgb24, 0),
        Frame::new("1280x720 rgb strided", [1280, 720], Rgb24, 64),
        Frame::new("1280x720 rgba", [1280, 720], Rgba32, 0),
        Frame::new("1280x720 bgr", [1280, 720], Bgr24, 0),
        Frame::new("1280x720 bgra", [1280, 720], Bgra32, 0),
        Frame::new("1920x1080 rgb", [1920, 1080], Rgb24, 0),
        Frame::new("1920x1080 rgba", [1920, 1080], Rgba32, 0),
        Frame::new("1920x1080 bgr", [1920, 1080], Bgr24, 0),
        Frame::new("1920x1080 bgra", [1920, 1080], Bgra32, 0),
        Frame::new("3840x2160 rgb", [3840, 2160], Rgb24, 0),
        Frame::new("3840x2160 rgba", [3840, 2160], Rgba32, 0),
        Frame::new("3840x2160 bgr", [3840, 2160], Bgr24, 0),
        Frame::new("3840x2160 bgra", [3840, 2160], Bgra32, 0),
    ];
    let sizes = env("FOLO_BENCH_SIZES", "");
    frames.retain(|f| {
        sizes.is_empty() || sizes.split(',').any(|s| s.trim() == format!("{}x{}", f.size[0], f.size[1]))
    });
    (opts, frames)
}

/// Whole calls on caller pixels, at each batch size in `FOLO_BENCH_BATCHES`.
fn frames(det: *const FoloDetector, iters: usize) {
    let (opts, frames) = frame_cases();
    for n in env("FOLO_BENCH_BATCHES", "1,4,8,16").split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let n: usize = n.parse().expect("FOLO_BENCH_BATCHES");
        for f in &frames {
            let sources = vec![f.data.clone(); n];
            let views: Vec<_> = sources.iter().map(|data| f.view(data)).collect();
            let (mut wall, mut bridge, mut input, mut dets) = (Vec::new(), Vec::new(), Vec::new(), 0);
            for i in 0..iters + 4 {
                let (w, b, p, d) = if n == 1 {
                    single(det, &views[0], &opts)
                } else {
                    (batch(det, &views, &opts), 0.0, 0.0, 0)
                };
                if i >= 4 {
                    wall.push(w);
                    bridge.push(b);
                    input.push(p);
                    dets = d;
                }
            }
            let (w, min) = (median(&mut wall), wall[0]);
            if n == 1 {
                let (b, p) = (median(&mut bridge), median(&mut input));
                println!(
                    "b1  {:<22} wall {w:>7.3} ms (min {min:>7.3})   bridge {b:>6.3} ms   input {p:>6.3} ms   {dets} det",
                    f.label
                );
            } else {
                println!(
                    "b{n:<2} {:<22} wall {w:>7.3} ms (min {min:>7.3})   {:>7.1} img/s",
                    f.label,
                    n as f64 * 1e3 / w
                );
            }
        }
    }
}

/// Time per frame when two threads predict on one detector at once.
fn callers(det: *const FoloDetector, iters: usize) {
    const CALLERS: usize = 2;
    let (opts, frames) = frame_cases();
    let token = det.addr();
    for f in &frames {
        let sources = vec![f.data.clone(); CALLERS];
        // Before the threads, so that a call that fails stops the bench instead of leaving the others at the barrier.
        (0..4).for_each(|_| _ = single(det, &f.view(&sources[0]), &opts));
        let start = std::sync::Barrier::new(CALLERS);
        let times: Vec<_> = std::thread::scope(|scope| {
            let callers: Vec<_> = sources
                .iter()
                .map(|data| {
                    let (start, opts) = (&start, &opts);
                    scope.spawn(move || {
                        let (det, view) = (ptr::without_provenance(token), f.view(data));
                        start.wait();
                        let begin = Instant::now();
                        (0..iters).for_each(|_| _ = single(det, &view, opts));
                        (begin, Instant::now())
                    })
                })
                .collect();
            callers.into_iter().map(|c| c.join().expect("caller")).collect()
        });
        let begin = times.iter().map(|t| t.0).min().expect("callers");
        let end = times.iter().map(|t| t.1).max().expect("callers");
        let ms = (end - begin).as_secs_f64() * 1e3;
        println!("c{CALLERS}  {:<22} wall {:>7.3} ms per frame", f.label, ms / (CALLERS * iters) as f64);
    }
}

fn main() {
    let only = env("FOLO_BENCH_ONLY", "frames,callers,results,tracker,files");
    let section = |name: &str| only.split(',').any(|s| s.trim() == name);
    let iters: usize = env("FOLO_BENCH_ITERS", "40").parse().expect("FOLO_BENCH_ITERS");
    let iters = iters.max(1);
    if section("tracker") {
        tracker(iters);
    }
    if !["frames", "callers", "results", "files"].into_iter().any(section) {
        return;
    }

    let dir = TestDir::new("ffi-bridge-bench");
    let (device, precision) = (env("FOLO_BENCH_DEVICE", "cpu"), env("FOLO_BENCH_PRECISION", "f32"));
    let imgsz: u32 = env("FOLO_BENCH_IMGSZ", "640").parse().expect("FOLO_BENCH_IMGSZ");
    let path = weights(&dir);
    let det = load(&path, &format!(r#"{{"device":"{device}","precision":"{precision}","imgsz":{imgsz}}}"#));
    println!(
        "ffi bridge: {} on {}, requested {device} at {precision}, imgsz {imgsz}, {} threads, {iters} iters",
        path.display(),
        resolved(det),
        rayon::current_num_threads()
    );
    if section("frames") {
        frames(det, iters);
    }
    if section("callers") {
        callers(det, iters);
    }
    if section("results") {
        results(det, iters);
    }
    if section("files") {
        files(det, &dir, iters);
    }
    // SAFETY: The handle came from a successful load and is freed once.
    unsafe { folo_detector_free(det) };
}
