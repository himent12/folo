//! What the C ABI adds around the predictor: image ingest, option parsing and result marshalling.
//!
//! Run with `cargo bench -p folo-ffi --bench bridge` (`FOLO_BENCH_WEIGHTS`, `FOLO_BENCH_DEVICE=cpu`,
//! `FOLO_BENCH_PRECISION=f32`, `FOLO_BENCH_IMGSZ=640`, `FOLO_BENCH_ITERS=40`, `FOLO_BENCH_BATCHES=1,8,16`,
//! `FOLO_BENCH_CONF=0.25`). Without weights it writes a small random `folo-n`.
//!
//! A single-image row splits each call with the predictor's own [`FoloTiming`](folo_ffi::FoloTiming): `bridge` is the
//! wall time minus `timing.total_ms` of the same call, so a noisy forward pass cancels out. Batched CPU forwards
//! overlap, so batch rows report wall time only. Use a small `FOLO_BENCH_IMGSZ` there to expose the ingest cost.

use std::ffi::CString;
use std::path::{Path, PathBuf};
use std::ptr;
use std::time::Instant;

use folo_ffi::{
    FoloDetector, FoloImageView, folo_batch_prediction_free, folo_detector_free, folo_detector_load,
    folo_detector_predict_batch_rgb, folo_detector_predict_image, folo_last_error, folo_prediction_free,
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

/// One source frame: pixels plus the view that describes them.
struct Frame {
    label: &'static str,
    data: Vec<u8>,
    size: [u32; 2],
    channels: u32,
    stride: usize,
}

impl Frame {
    fn new(label: &'static str, size: [u32; 2], channels: u32, pad: usize) -> Self {
        let img = folo_vision::preset::synthetic_probe_image(size[0], size[1]);
        let row = size[0] as usize * channels as usize;
        let stride = row + pad;
        let mut data = vec![255u8; stride * size[1] as usize];
        for (dst, src) in data.chunks_exact_mut(stride).zip(img.data.chunks_exact(size[0] as usize * 3)) {
            for (d, s) in dst[..row].chunks_exact_mut(channels as usize).zip(src.as_chunks::<3>().0) {
                d[..3].copy_from_slice(s);
            }
        }
        Self { label, data, size, channels, stride: if pad == 0 { 0 } else { stride } }
    }

    fn view(&self) -> FoloImageView {
        FoloImageView {
            data: self.data.as_ptr(),
            data_len: self.data.len(),
            width: self.size[0],
            height: self.size[1],
            channels: self.channels,
            stride_bytes: self.stride,
        }
    }
}

/// `(wall, bridge, detections)` of one single-image call.
fn single(det: *const FoloDetector, view: &FoloImageView, opts: &CString) -> (f64, f64, usize) {
    let mut out = ptr::null_mut();
    let t = Instant::now();
    // SAFETY: The handle, view, options and output slot all live through the call.
    check(unsafe { folo_detector_predict_image(det, view, opts.as_ptr(), &mut out) });
    // SAFETY: The call succeeded, so `out` owns one prediction until it is freed once below.
    let (inside, n) = unsafe { ((*out).timing.total_ms, (*out).num_detections) };
    unsafe { folo_prediction_free(out) };
    let wall = t.elapsed().as_secs_f64() * 1e3;
    (wall, wall - inside, n)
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

fn main() {
    let dir = TestDir::new("ffi-bridge-bench");
    let (device, precision) = (env("FOLO_BENCH_DEVICE", "cpu"), env("FOLO_BENCH_PRECISION", "f32"));
    let imgsz: u32 = env("FOLO_BENCH_IMGSZ", "640").parse().expect("FOLO_BENCH_IMGSZ");
    let iters: usize = env("FOLO_BENCH_ITERS", "40").parse().expect("FOLO_BENCH_ITERS");
    let conf: f32 = env("FOLO_BENCH_CONF", "0.25").parse().expect("FOLO_BENCH_CONF");
    let path = weights(&dir);
    let det = load(&path, &format!(r#"{{"device":"{device}","precision":"{precision}","imgsz":{imgsz}}}"#));
    let opts = CString::new(format!(r#"{{"preset":"balanced","conf":{conf}}}"#)).unwrap();
    println!(
        "ffi bridge: {} on {device} ({precision}), imgsz {imgsz}, {} threads, {iters} iters",
        path.display(),
        rayon::current_num_threads()
    );

    let frames = [
        Frame::new("640x640 rgb", [640, 640], 3, 0),
        Frame::new("1280x720 rgb", [1280, 720], 3, 0),
        Frame::new("1280x720 rgb strided", [1280, 720], 3, 64),
        Frame::new("1280x720 rgba", [1280, 720], 4, 0),
        Frame::new("1920x1080 rgb", [1920, 1080], 3, 0),
        Frame::new("1920x1080 rgba", [1920, 1080], 4, 0),
    ];
    for n in env("FOLO_BENCH_BATCHES", "1,8,16").split(',').map(|s| s.trim().parse::<usize>().expect("batch"))
    {
        for f in &frames {
            let (view, mut wall, mut bridge, mut dets) = (f.view(), Vec::new(), Vec::new(), 0);
            let views = vec![view; n];
            for i in 0..iters + 4 {
                let (w, b, d) =
                    if n == 1 { single(det, &view, &opts) } else { (batch(det, &views, &opts), 0.0, 0) };
                if i >= 4 {
                    wall.push(w);
                    bridge.push(b);
                    dets = d;
                }
            }
            let (w, min) = (median(&mut wall), wall[0]);
            if n == 1 {
                let b = median(&mut bridge);
                println!(
                    "b1  {:<22} wall {w:>7.3} ms (min {min:>7.3})   bridge {b:>6.3} ms (min {:>6.3})   {dets} det",
                    f.label, bridge[0]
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
    // SAFETY: The handle came from a successful load and is freed once.
    unsafe { folo_detector_free(det) };
}
