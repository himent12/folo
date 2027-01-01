//! CPU-only replay of every tracker on precomputed detections, upright and rotated, camera motion compensation by frame
//! size, and the identity errors on scenes with known identities. Run with cargo bench -p folo-vision --bench tracking.
use std::hint::black_box;
use std::time::Instant;

use folo_data::Image;
use folo_vision::obb::{ObbBox, ObbDetection};
use folo_vision::track::{
    AffineWarp, BotSortConfig, CameraMotion, FrameContext, GmcMethod, MultiObjectTracker, ObbTracker,
    OcSortConfig, TrackerConfig, TrackerKind,
};
use folo_vision::{Detection, Xyxy};

// The tests read more of it.
#[allow(dead_code)]
#[path = "../tests/detect/track_scenes.rs"]
mod track_scenes;
use track_scenes::{
    Errors, Ground, dancers, diagonal_lanes, follow, follow_turned, follow_upright, moving_camera,
};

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

fn replay<D, T>(input: &[Vec<D>], mut update: impl FnMut(&[D]) -> T, times: &mut Vec<u128>) {
    for frame in input {
        let start = Instant::now();
        let active = update(black_box(frame));
        times.push(start.elapsed().as_nanos());
        black_box(active);
    }
}

/// The percentiles of ten replays after one to warm up. `replay` runs a new tracker over the scene.
fn time(mut replay: impl FnMut(&mut Vec<u128>)) -> (u128, u128) {
    let mut times = Vec::with_capacity(10 * FRAMES);
    replay(&mut times);
    times.clear();
    (0..10).for_each(|_| replay(&mut times));
    percentiles(&mut times)
}

fn percentiles(times: &mut [u128]) -> (u128, u128) {
    times.sort_unstable();
    (times[times.len() / 2], times[times.len() * 95 / 100])
}

fn updates() {
    for (n, scene) in [
        (4, Scene::Moving),
        (16, Scene::Moving),
        (96, Scene::Moving),
        (300, Scene::Moving),
        (96, Scene::Ambiguous),
        (96, Scene::Miss),
    ] {
        let input = frames(n, scene);
        // The same boxes, each turned by an angle of its own.
        let turn = |(i, d): (usize, &Detection)| {
            let ((cx, cy), (w, h)) = (d.bbox.center(), (d.bbox.width(), d.bbox.height()));
            let angle = (i * 7 % 22) as f32 * 0.14;
            ObbDetection { bbox: ObbBox::new(cx, cy, w, h, angle), score: d.score, class: d.class }
        };
        let turned: Vec<Vec<_>> = input.iter().map(|f| f.iter().enumerate().map(turn).collect()).collect();
        for kind in TrackerKind::ALL {
            let mut cfg = TrackerConfig::from(kind);
            cfg.shared_mut().track_buffer = if scene == Scene::Miss { 300 } else { 30 };
            let (p50, p95) = time(|times| {
                let mut tracker = MultiObjectTracker::new(cfg.clone()).unwrap();
                replay(&input, |frame| tracker.update(frame), times);
            });
            let (t50, t95) = time(|times| {
                let mut tracker = ObbTracker::new(cfg.clone()).unwrap();
                replay(&turned, |frame| tracker.update(frame), times);
            });
            println!("{kind} {scene:?} {n}: p50 {p50} ns, p95 {p95} ns; rotated p50 {t50} ns, p95 {t95} ns");
        }
    }
}

/// Each pixel of `image` as a square of `k` by `k`.
fn enlarge(image: &Image, k: usize) -> Image {
    let mut data = Vec::with_capacity(image.data.len() * k * k);
    for row in image.data.chunks_exact(image.stride()) {
        let wide: Vec<u8> = row.as_chunks::<3>().0.iter().flat_map(|p| p.repeat(k)).collect();
        (0..k).for_each(|_| data.extend_from_slice(&wide));
    }
    Image::from_raw(image.width * k as u32, image.height * k as u32, data).unwrap()
}

fn camera_motion() {
    let ground = Ground::new(900, 5);
    let small: Vec<Image> = (0..4)
        .map(|i| {
            let (x, y) = (430.0 + 9.0 * (i % 2) as f64, 440.0 + 6.0 * (i / 2) as f64);
            ground.picture(640, 360, &track_scenes::view((640, 360), x, y, 1.0, 0.002 * i as f64))
        })
        .collect();
    let dets = &frames(16, Scene::Moving)[0];
    for k in [1, 2, 3, 6] {
        let images: Vec<Image> = small.iter().map(|i| enlarge(i, k)).collect();
        let reid = BotSortConfig { with_reid: true, ..Default::default() };
        let mut tracker = MultiObjectTracker::new(TrackerConfig::BotSort(reid)).unwrap();
        let (mut camera, mut alone, mut whole) = (CameraMotion::new(), Vec::new(), Vec::new());
        for t in 0..200 {
            let image = &images[t % images.len()];
            let start = Instant::now();
            let warp = camera.estimate(image.width, image.height, black_box(&image.data), &[]).unwrap();
            alone.push(start.elapsed().as_nanos());
            assert!(t == 0 || warp != AffineWarp::IDENTITY);
            let start = Instant::now();
            let context = FrameContext::new().with_image(image).unwrap();
            black_box(tracker.update_with(dets, &context).unwrap());
            whole.push(start.elapsed().as_nanos());
        }
        let ((a50, a95), (w50, w95)) = (percentiles(&mut alone), percentiles(&mut whole));
        println!(
            "camera motion {}x{}: p50 {:.2} ms, p95 {:.2} ms; botsort with motion and color, {} objects: \
             p50 {:.2} ms, p95 {:.2} ms",
            images[0].width,
            images[0].height,
            a50 as f64 / 1e6,
            a95 as f64 / 1e6,
            dets.len(),
            w50 as f64 / 1e6,
            w95 as f64 / 1e6,
        );
    }
}

fn identities() {
    let blind = BotSortConfig { gmc: GmcMethod::None, ..Default::default() };
    let steady = OcSortConfig { gmc: GmcMethod::SparseBlockFlow, ..Default::default() };
    let trackers: [(&str, TrackerConfig); 5] = [
        ("bytetrack", TrackerKind::ByteTrack.into()),
        ("botsort without camera motion", TrackerConfig::BotSort(blind)),
        ("botsort", TrackerKind::BotSort.into()),
        ("ocsort", TrackerKind::OcSort.into()),
        ("ocsort with camera motion", TrackerConfig::OcSort(steady)),
    ];
    let table = |scene: &str, seeds: u64, make: &dyn Fn(u64) -> Vec<track_scenes::Frame>| {
        let mut sums = [Errors::default(); 5];
        for seed in 1..=seeds {
            let frames = make(seed);
            for ((_, cfg), sum) in trackers.iter().zip(&mut sums) {
                *sum += follow(&mut MultiObjectTracker::new(cfg.clone()).unwrap(), &frames);
            }
        }
        for ((name, _), e) in trackers.iter().zip(sums) {
            println!(
                "{scene}, {seeds} seeds, {name}: {} ID switches, {} IDs, {} of {} objects missed",
                e.switches, e.ids, e.missed, e.objects
            );
        }
    };
    table("moving camera", 4, &|seed| moving_camera(seed, 70));
    table("dancers", 12, &|seed| dancers(seed, 160));
}

/// Rotated boxes against the upright boxes around them, on the same detections.
fn rotated_identities() {
    let seeds = 12;
    let scenes = [("diagonal lanes", false), ("diagonal lanes, ships collide", true)];
    for ((scene_name, collide), kind) in scenes.into_iter().flat_map(|s| TrackerKind::ALL.map(|k| (s, k))) {
        let (mut turned, mut upright) = (Errors::default(), Errors::default());
        for scene in (1..=seeds).map(|seed| diagonal_lanes(seed, 160, collide)) {
            turned += follow_turned(&mut ObbTracker::new(kind).unwrap(), &scene);
            upright += follow_upright(&mut MultiObjectTracker::new(kind).unwrap(), &scene);
        }
        for (name, e) in [("rotated boxes", turned), ("upright boxes", upright)] {
            println!(
                "{scene_name}, {seeds} seeds, {kind}, {name}: {} ID switches, {} IDs, {} of {} objects missed",
                e.switches, e.ids, e.missed, e.objects
            );
        }
    }
}

fn main() {
    updates();
    camera_motion();
    identities();
    rotated_identities();
}
