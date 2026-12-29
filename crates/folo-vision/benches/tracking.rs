//! CPU-only ByteTracker replay. Run with cargo bench -p folo-vision --bench tracking.
use std::hint::black_box;
use std::time::Instant;

use folo_vision::{ByteTracker, Detection, TrackConfig, Xyxy};

const FRAMES: usize = 300;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Scene {
    Moving,
    Ambiguous,
    Miss,
}

fn frames(n: usize, scene: Scene) -> Vec<Vec<Detection>> {
    let cols = match n {
        4 => 2,
        16 => 4,
        96 => 12,
        _ => 20,
    };
    let (width, height) = if n <= 16 { (640, 640) } else { (1280, 720) };
    (0..FRAMES)
        .map(|t| {
            let mut boxes = Vec::new();
            for i in 0..n {
                let phase = (t + 7 * i) % 30;
                let mut score = 0.9;
                if t > 0 && scene == Scene::Moving {
                    match phase {
                        0..=1 => continue,
                        10..=13 => score = 0.25,
                        _ => {}
                    }
                }
                let mut x = (2 * (i % cols) + 1) * width / (2 * cols);
                let mut y = (2 * (i / cols) + 1) * height / (2 * (n / cols));
                if scene == Scene::Miss {
                    // Keep the original tracks coasting. Later boxes cannot spawn.
                    y = if t == 0 { y / 3 } else { y / 3 + height / 2 };
                    if t > 0 {
                        score = 0.55;
                    }
                } else if i % 4 == 1 && n >= 96 {
                    // Same-class neighbors overlap. Duplicate some boxes to force tied minima.
                    x = (2 * (i % cols - 1) + 1) * width / (2 * cols);
                    if scene != Scene::Ambiguous || i % 12 != 1 {
                        x += 22;
                    }
                }
                let phase = (t + i / 2 * 11) % 40;
                let cx = (x + phase.abs_diff(20) / 2) as f32 - 5.0;
                let cy = (y + phase.abs_diff(20) / 4) as f32 - 2.0;
                boxes.push(Detection {
                    bbox: Xyxy::new(cx - 18.0, cy - 17.0, cx + 18.0, cy + 17.0),
                    class: [0, 0, 1, 2][i % 4],
                    score,
                });
            }
            let shift = t % boxes.len().max(1);
            boxes.rotate_left(shift);
            boxes
        })
        .collect()
}

fn replay(input: &[Vec<Detection>], cfg: &TrackConfig, times: &mut Vec<u128>) {
    let mut tracker = ByteTracker::new(cfg.clone()).unwrap();
    for frame in input {
        let start = Instant::now();
        let active = tracker.update(black_box(frame));
        times.push(start.elapsed().as_nanos());
        black_box(active);
    }
}

fn main() {
    for (n, scene) in [
        (4, Scene::Moving),
        (16, Scene::Moving),
        (96, Scene::Moving),
        (300, Scene::Moving),
        (96, Scene::Ambiguous),
        (96, Scene::Miss),
    ] {
        let input = frames(n, scene);
        let cfg =
            TrackConfig { track_buffer: if scene == Scene::Miss { 300 } else { 30 }, ..Default::default() };
        let mut times = Vec::with_capacity(10 * FRAMES);
        replay(&input, &cfg, &mut times);
        times.clear();
        for _ in 0..10 {
            replay(&input, &cfg, &mut times);
        }
        times.sort_unstable();
        println!(
            "{scene:?} {n}: p50 {} ns, p95 {} ns",
            times[times.len() / 2],
            times[times.len() * 95 / 100]
        );
    }
}
