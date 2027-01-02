//! JPEG encoding against the `image` crate's encoder, whose bytes it has to give, and warps that rotate, or tilt the
//! image in perspective.
//!
//! `cargo bench -p folo-data --bench jpeg_warp [-- --images DIR] [--count N] [--rounds N]`
//!
//! `--images` takes the first `--count` (default 16) images of a folder instead of generated ones. The sides of a
//! comparison take turns, `--rounds` (default 15) times. Run it with `RAYON_NUM_THREADS=1` for one thread.

use folo_data::warp::{Affine, Projective, warp_projective};
use folo_data::{Image, ImageFormat, encode, is_image_path, read_image, resize::resize};
use std::hint::black_box;
use std::time::Instant;

/// Prints the median time per image of each side, and the median over the rounds of its ratio to the last side.
fn compare(name: &str, images: usize, rounds: usize, sides: &mut [(&str, &mut dyn FnMut())]) {
    let mut times = vec![Vec::with_capacity(rounds); sides.len()];
    // The first round warms up.
    for round in 0..=rounds {
        for turn in 0..sides.len() {
            let i = (turn + round) % sides.len();
            let start = Instant::now();
            (sides[i].1)();
            if round > 0 {
                times[i].push(start.elapsed().as_secs_f64() * 1e3 / images as f64);
            }
        }
    }
    let median = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    print!("| {name:<26} |");
    let last = &times[times.len() - 1];
    for ((side, _), time) in sides.iter().zip(&times) {
        let ratio = median(time.iter().zip(last).map(|(a, b)| a / b).collect());
        print!(" {side} {:.3} ms ({ratio:.2}x) |", median(time.clone()));
    }
    println!();
}

/// Soft shapes with a little noise, which compress about as well as a photo.
fn generated(seed: usize) -> Image {
    let (w, h) = (640, 480);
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

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let value = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1));
    let number = |name: &str, default: usize| value(name).map_or(default, |v| v.parse().expect(name));
    let (count, rounds) = (number("--count", 16).max(1), number("--rounds", 15).max(1));
    let photos: Vec<Image> = match value("--images") {
        None => (0..count).map(generated).collect(),
        Some(dir) => {
            let mut paths: Vec<_> = std::fs::read_dir(dir)
                .expect(dir)
                .map(|e| e.expect(dir).path())
                .filter(|p| is_image_path(p))
                .collect();
            paths.sort();
            paths.iter().take(count).map(|p| read_image(p).expect("an image")).collect()
        }
    };
    assert!(!photos.is_empty(), "no images");
    let n = photos.len();
    println!("{n} images, {} threads", rayon::current_num_threads());

    let frames: Vec<Image> = photos.iter().map(|p| resize(p, 64, 64)).collect();
    for (size, set) in [("photo", &photos), ("64x64 frame", &frames)] {
        for quality in [75, 95] {
            let fast = |img: &Image| encode(img, ImageFormat::Jpeg(quality)).unwrap();
            let reference = |img: &Image| {
                let mut out = Vec::new();
                image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, quality)
                    .encode(&img.data, img.width, img.height, image::ExtendedColorType::Rgb8)
                    .unwrap();
                out
            };
            assert!(set.iter().all(|img| fast(img) == reference(img)), "the files differ");
            // Small frames in batches, to time more than the clock.
            let repeats = if size == "photo" { 1 } else { 32 };
            let run = |encode: &dyn Fn(&Image) -> Vec<u8>| {
                for img in (0..repeats).flat_map(|_| set) {
                    black_box(encode(black_box(img)));
                }
            };
            compare(
                &format!("encode {size}, q{quality}"),
                n * repeats,
                rounds,
                &mut [("image", &mut || run(&reference)), ("folo-data", &mut || run(&fast))],
            );
        }
    }

    // The centre of each image goes to the centre of a 640 x 640 output, its long side fitted.
    let place = |img: &Image, tilt: Projective, degrees: f64| {
        let scale = 640.0 / f64::from(img.width.max(img.height));
        Projective::from(Affine::translate(-f64::from(img.width) / 2.0, -f64::from(img.height) / 2.0))
            .then(&tilt)
            .then(&Affine::rotate(degrees).then(&Affine::scale(scale, scale)).into())
            .then(&Affine::translate(320.0, 320.0).into())
    };
    let run = |tilt: Projective, degrees: f64| {
        for img in &photos {
            black_box(warp_projective(img, &place(img, tilt, degrees), 640, 640, [114; 3]));
        }
    };
    let flat = Projective::from(Affine::IDENTITY);
    compare(
        "warp to 640x640",
        n,
        rounds,
        &mut [
            ("perspective", &mut || run(Projective::tilt(5e-4, -3e-4), 5.0)),
            ("rotated", &mut || run(flat, 5.0)),
            ("upright", &mut || run(flat, 0.0)),
        ],
    );
}
