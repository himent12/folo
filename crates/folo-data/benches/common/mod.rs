#![allow(dead_code)]

use folo_data::{Image, is_image_path};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Soft shapes with a little noise, which compress about as well as a photo.
pub fn generated_photo(seed: usize, (w, h): (usize, usize)) -> Image {
    let mut noise = seed as u32 + 1;
    let data = (0..w * h * 3).map(|i| {
        let (x, y, c) = ((i / 3 % w) as f32, (i / 3 / w) as f32, i % 3);
        noise = noise.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let wave = (x * 0.02 + seed as f32).sin() * (y * 0.03 + c as f32).cos();
        let edge =
            if ((x / 60.0) as usize + (y / 45.0) as usize + seed).is_multiple_of(3) { 40.0 } else { 0.0 };
        (110.0 + 60.0 * wave + edge + (noise >> 29) as f32) as u8
    });
    Image { width: w as u32, height: h as u32, data: data.collect() }
}

/// Return the median of a non-empty `f64` slice (interpolating even-length slices when `interp` is true).
pub fn median_f64(mut v: Vec<f64>, interp: bool) -> f64 {
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if interp && n.is_multiple_of(2) { (v[n / 2 - 1] + v[n / 2]) * 0.5 } else { v[n / 2] }
}

/// Return the CLI argument following `flag`, if present.
pub fn arg_val<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).map(String::as_str)
}

/// Parse a `usize` CLI argument or return `default`.
pub fn arg_usize(args: &[String], flag: &str, default: usize) -> usize {
    arg_val(args, flag).and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// Parse a `usize` CLI argument, panicking on an invalid integer.
pub fn arg_usize_strict(args: &[String], flag: &str, default: usize) -> usize {
    arg_val(args, flag).map_or(default, |v| v.parse().expect(flag))
}

/// Return `true` when `flag` appears in `args`.
pub fn arg_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

/// Read up to `count` sorted image paths from directory `dir`.
pub fn sorted_image_paths(dir: impl AsRef<Path>, count: usize) -> Vec<PathBuf> {
    let dir = dir.as_ref();
    let msg = dir.display().to_string();
    let mut paths: Vec<_> = std::fs::read_dir(dir)
        .expect(&msg)
        .map(|e| e.expect(&msg).path())
        .filter(|p| is_image_path(p))
        .collect();
    paths.sort();
    paths.truncate(count);
    paths
}

/// Warm up once, time `n` calls to `f`, and print a markdown throughput table row.
pub fn bench_per_image(label: &str, col_w: usize, rate_prec: usize, n: usize, mut f: impl FnMut(usize)) {
    f(0);
    let t = Instant::now();
    for i in 0..n {
        f(i);
    }
    let s = t.elapsed().as_secs_f64();
    println!("| {label:<col_w$} | {:>8.3} | {:>9.rate_prec$} |", s * 1e3 / n as f64, n as f64 / s);
}
