//! Host inference from decoded RGB into reused network input buffers.
//! Run with `RAYON_NUM_THREADS=1 cargo bench -p folo-data --bench letterbox`.

use folo_data::{Image, Letterbox, LetterboxOptions, PAD_VALUE};
use std::hint::black_box;
use std::time::Instant;

fn measure(label: &str, mut run: impl FnMut()) {
    const REPS: usize = 200;
    for _ in 0..20 {
        run();
    }
    let start = Instant::now();
    for _ in 0..REPS {
        run();
    }
    let ms = start.elapsed().as_secs_f64() * 1000.0 / REPS as f64;
    println!("{label} {ms:.6} ms/image {:.1} images/s", 1000.0 / ms);
}

fn main() {
    println!("Rayon threads: {}", rayon::current_num_threads());
    for (w, h) in [(1920, 1080), (1280, 720), (1000, 750), (640, 360), (500, 375)] {
        let data = (0..w * h * 3).map(|i| (i * 89 + i / 23) as u8).collect();
        let img = Image::from_raw(w, h, data).unwrap();
        let lb = Letterbox::compute(w, h, 640, 640, &LetterboxOptions::default());
        let mut planar = vec![0.0; 3 * 640 * 640];
        let mut packed = vec![0; 640 * 640];
        measure(&format!("{w}x{h} planar"), || {
            lb.apply_planar_f32(black_box(&img), PAD_VALUE, 1.0 / 255.0, black_box(&mut planar));
        });
        measure(&format!("{w}x{h} RGB0"), || {
            lb.apply_rgb0_u8(black_box(&img), PAD_VALUE, black_box(&mut packed));
        });
    }
}
