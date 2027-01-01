//! Seeded synthetic scenes with known identities, and the identity errors a tracker makes on them. The `tracking`
//! bench includes this file too.

use std::collections::BTreeMap;

use folo_data::Image;
use folo_vision::obb::{ObbBox, ObbDetection};
use folo_vision::track::{AffineWarp, FrameContext, MultiObjectTracker, ObbTracker, TrackedDetection};
use folo_vision::{Detection, Xyxy};

pub struct Random(pub u64);

impl Random {
    pub fn unit(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }

    pub fn between(&mut self, low: f32, high: f32) -> f32 {
        low + (high - low) * self.unit()
    }
}

pub struct Frame {
    pub image: Option<Image>,
    pub detections: Vec<Detection>,
    /// Every object in view and where it is, detected or not.
    pub truth: Vec<(u32, Xyxy)>,
    /// The real camera motion since the frame before.
    pub warp: AffineWarp,
}

/// A detection of `b` with corners off by up to `noise` of its size.
fn detect(b: &Xyxy, score: f32, noise: f32, rng: &mut Random) -> Detection {
    let (nx, ny) = (noise * b.width(), noise * b.height());
    let mut off = |v: f32, n: f32| v + rng.between(-n, n);
    let bbox = Xyxy::new(off(b.x1, nx), off(b.y1, ny), off(b.x2, nx), off(b.y2, ny));
    Detection { bbox, score, class: 0 }
}

/// A textured ground: smooth noise at three scales, and tiles with hard edges.
pub struct Ground {
    side: usize,
    pixels: Vec<[f32; 3]>,
}

impl Ground {
    pub fn new(side: usize, seed: u64) -> Self {
        let mut rng = Random(seed);
        let mut pixels = vec![[110.0f32; 3]; side * side];
        for (cell, height) in [(64usize, 45.0f32), (17, 30.0), (5, 18.0)] {
            let n = side / cell + 2;
            let knots: Vec<f32> = (0..n * n).map(|_| rng.between(-height, height)).collect();
            for (i, p) in pixels.iter_mut().enumerate() {
                let (x, y) = ((i % side) as f32 / cell as f32, (i / side) as f32 / cell as f32);
                let (k, fx, fy) = (y as usize * n + x as usize, x.fract(), y.fract());
                let mix = |k: usize| knots[k] + fx * (knots[k + 1] - knots[k]);
                let v = mix(k) + fy * (mix(k + n) - mix(k));
                *p = p.map(|c| c + v);
            }
        }
        for _ in 0..side * side / 6000 {
            let (x, y) = (rng.unit() * side as f32, rng.unit() * side as f32);
            let (w, h, shade) = (rng.between(8.0, 40.0), rng.between(8.0, 40.0), rng.between(-45.0, 45.0));
            for py in y as usize..((y + h) as usize).min(side) {
                for p in &mut pixels[py * side..][x as usize..((x + w) as usize).min(side)] {
                    *p = p.map(|c| c + shade);
                }
            }
        }
        Ground { side, pixels }
    }

    fn at(&self, x: f64, y: f64) -> [f32; 3] {
        let limit = (self.side - 2) as f64;
        let (x, y) = (x.clamp(0.0, limit), y.clamp(0.0, limit));
        let (i, fx, fy) = (y as usize * self.side + x as usize, x.fract() as f32, y.fract() as f32);
        std::array::from_fn(|c| {
            let mix = |i: usize| self.pixels[i][c] + fx * (self.pixels[i + 1][c] - self.pixels[i][c]);
            mix(i) + fy * (mix(i + self.side) - mix(i))
        })
    }

    /// The picture of a camera that maps the ground point `p` to `view(p)`.
    pub fn picture(&self, width: u32, height: u32, view: &AffineWarp) -> Image {
        let back = inverse(view);
        let mut image = Image::new(width, height, [0; 3]);
        for (i, p) in image.data.as_chunks_mut().0.iter_mut().enumerate() {
            let (x, y) = ((i % width as usize) as f64 + 0.5, (i / width as usize) as f64 + 0.5);
            let (gx, gy) = back.apply(x, y);
            *p = self.at(gx - 0.5, gy - 0.5).map(|v| v.round().clamp(0.0, 255.0) as u8);
        }
        image
    }
}

pub fn inverse(w: &AffineWarp) -> AffineWarp {
    let det = w.a * w.d - w.b * w.c;
    let (a, b, c, d) = (w.d / det, -w.b / det, -w.c / det, w.a / det);
    AffineWarp { a, b, c, d, tx: -(a * w.tx + b * w.ty), ty: -(c * w.tx + d * w.ty) }
}

/// First `first`, then `second`.
pub fn compose(first: &AffineWarp, second: &AffineWarp) -> AffineWarp {
    let (tx, ty) = second.apply(first.tx, first.ty);
    AffineWarp {
        a: second.a * first.a + second.b * first.c,
        b: second.a * first.b + second.b * first.d,
        c: second.c * first.a + second.d * first.c,
        d: second.c * first.b + second.d * first.d,
        tx,
        ty,
    }
}

/// A camera that looks at the ground point `(x, y)` with a zoom and a roll.
pub fn view(size: (u32, u32), x: f64, y: f64, zoom: f64, roll: f64) -> AffineWarp {
    let (s, c) = (zoom * roll.sin(), zoom * roll.cos());
    let (cx, cy) = (size.0 as f64 / 2.0, size.1 as f64 / 2.0);
    AffineWarp { a: c, b: -s, c: s, d: c, tx: cx - c * x + s * y, ty: cy - s * x - c * y }
}

/// Colors of shirts and trousers.
const COLORS: [[u8; 3]; 8] = [
    [200, 40, 40],
    [40, 60, 200],
    [40, 170, 60],
    [230, 210, 50],
    [240, 240, 240],
    [25, 25, 30],
    [160, 60, 180],
    [240, 130, 30],
];

/// People who walk slowly while a hand-held camera rests, whips aside, zooms and shakes. A whip moves the picture by
/// more than the width of a person from one frame to the next.
pub fn moving_camera(seed: u64, frames: usize) -> Vec<Frame> {
    let size = (480u32, 270u32);
    let (ground, mut rng) = (Ground::new(1000, seed ^ 0x5eed), Random(seed));
    // Position, velocity, height and colors on the ground.
    let people: Vec<_> = (0..14)
        .map(|i| {
            let (x, y) = (330.0 + 65.0 * (i % 7) as f32, 430.0 + 95.0 * (i / 7) as f32);
            let (vx, vy) = (rng.between(-1.0, 1.0), rng.between(-0.4, 0.4));
            let at = (x + rng.between(-15.0, 15.0), y + rng.between(-20.0, 20.0));
            (at, (vx, vy), rng.between(42.0, 60.0), COLORS[i % 8], COLORS[(i * 3 + 5) % 8])
        })
        .collect();
    let (mut x, mut y, mut zoom) = (500.0f64, 480.0f64, 1.0f64);
    let mut last: Option<AffineWarp> = None;
    let mut out = Vec::new();
    for t in 0..frames {
        // Ten frames at rest, then four of a whip that alternates its direction.
        let (phase, turn) = (t % 14, t / 14);
        if phase >= 10 {
            x += if turn % 2 == 0 { 26.0 } else { -26.0 };
            y += if turn % 4 < 2 { 7.0 } else { -7.0 };
            zoom *= if turn % 2 == 0 { 1.02 } else { 1.0 / 1.02 };
        }
        let shake = (rng.between(-3.0, 3.0) as f64, rng.between(-3.0, 3.0) as f64);
        let camera = view(size, x + shake.0, y + shake.1, zoom, rng.between(-0.008, 0.008) as f64);
        let mut image = ground.picture(size.0, size.1, &camera);
        let (mut detections, mut truth) = (Vec::new(), Vec::new());
        for (id, &((px, py), (vx, vy), height, shirt, trousers)) in people.iter().enumerate() {
            let (cx, cy) = (px + vx * t as f32, py + vy * t as f32);
            let (hw, hh) = (0.2 * height, 0.5 * height);
            let b = camera.apply_box(&Xyxy::new(cx - hw, cy - hh, cx + hw, cy + hh));
            let shown = b.clip(size.0 as f32, size.1 as f32);
            if shown.area() < 0.7 * b.area() {
                continue;
            }
            let [x1, y1, x2, y2] = b.to_array().map(|v| v.round() as i64);
            let waist = y1 + (y2 - y1) * 11 / 20;
            image.fill_rect(x1, y1, x2, waist, shirt);
            image.fill_rect(x1, waist, x2, y2, trousers);
            truth.push((id as u32, shown));
            if rng.unit() > 0.05 {
                let score = rng.between(0.65, 0.95);
                detections.push(detect(&shown, score, 0.03, &mut rng));
            }
        }
        let warp = last.map_or(AffineWarp::IDENTITY, |l| compose(&inverse(&l), &camera));
        last = Some(camera);
        out.push(Frame { image: Some(image), detections, truth, warp });
    }
    out
}

/// Dancers seen by a camera that stands still. Each sways along a figure of eight, so it keeps turning, passes in
/// front of its neighbors, and once in 40 frames is not detected for 8 to 15.
pub fn dancers(seed: u64, frames: usize) -> Vec<Frame> {
    let mut rng = Random(seed);
    let people: Vec<_> = (0..10)
        .map(|i| {
            let center = (140.0 + 150.0 * (i % 5) as f32, 170.0 + 210.0 * (i / 5) as f32);
            let reach = (rng.between(40.0, 80.0), rng.between(8.0, 30.0));
            let (pace, start) = (rng.between(0.05, 0.1), rng.between(0.0, std::f32::consts::TAU));
            let hidden_from = 12 + (rng.unit() * 28.0) as usize;
            (center, reach, pace, start, hidden_from, 8 + (rng.unit() * 8.0) as usize)
        })
        .collect();
    (0..frames)
        .map(|t| {
            let (mut detections, mut truth) = (Vec::new(), Vec::new());
            for (id, &(center, reach, pace, start, hidden_from, gap)) in people.iter().enumerate() {
                let at = start + pace * t as f32;
                let (cx, cy) = (center.0 + reach.0 * at.sin(), center.1 + reach.1 * (2.0 * at).sin());
                let b = Xyxy::new(cx - 32.0, cy - 85.0, cx + 32.0, cy + 85.0);
                truth.push((id as u32, b));
                if t < hidden_from || (t - hidden_from) % 40 >= gap {
                    let score = rng.between(0.65, 0.95);
                    detections.push(detect(&b, score, 0.03, &mut rng));
                }
            }
            Frame { image: None, detections, truth, warp: AffineWarp::IDENTITY }
        })
        .collect()
}

/// Identity errors against the truth.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Errors {
    /// Times an object's track ID differed from the one it had before.
    pub switches: usize,
    /// Track IDs reported.
    pub ids: usize,
    /// Detected objects that no track covered.
    pub missed: usize,
    /// Detected objects.
    pub objects: usize,
}

impl std::ops::AddAssign for Errors {
    fn add_assign(&mut self, o: Self) {
        self.switches += o.switches;
        self.ids += o.ids;
        self.missed += o.missed;
        self.objects += o.objects;
    }
}

/// Runs `tracker` over `scene` and counts its errors. A track covers an object from an IoU of 0.5, best pairs first.
pub fn follow(tracker: &mut MultiObjectTracker, scene: &[Frame]) -> Errors {
    let (mut errors, mut owner, mut ids) = (Errors::default(), BTreeMap::new(), Vec::new());
    for frame in scene {
        let mut context = FrameContext::new();
        if let Some(image) = &frame.image {
            context = context.with_image(image).unwrap();
        }
        let tracks: Vec<TrackedDetection> = tracker.update_with(&frame.detections, &context).unwrap();
        ids.extend(tracks.iter().map(|t| t.track_id));
        let mut pairs = Vec::new();
        for (id, b) in &frame.truth {
            for t in &tracks {
                let iou = folo_vision::boxes::box_iou(b, &t.bbox);
                if iou >= 0.5 {
                    pairs.push((iou, *id, t.track_id));
                }
            }
        }
        pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then((a.1, a.2).cmp(&(b.1, b.2))));
        let (mut objects, mut used) = (Vec::new(), Vec::new());
        for (_, id, track) in pairs {
            if objects.contains(&id) || used.contains(&track) {
                continue;
            }
            objects.push(id);
            used.push(track);
            errors.switches += owner.insert(id, track).is_some_and(|before| before != track) as usize;
        }
        errors.missed += frame.detections.len().saturating_sub(objects.len());
        errors.objects += frame.detections.len();
    }
    ids.sort_unstable();
    ids.dedup();
    errors.ids = ids.len();
    errors
}

/// Rotated detections of one frame, and which object each one is.
pub struct TurnedFrame {
    pub detections: Vec<ObbDetection>,
    pub ids: Vec<u32>,
}

/// The same rectangle in one of its descriptions: turned by half circles, or by a quarter with the sides swapped.
pub fn redescribe(b: ObbBox, quarters: i32) -> ObbBox {
    let angle = b.angle + quarters as f32 * std::f32::consts::FRAC_PI_2;
    if quarters % 2 == 0 { ObbBox { angle, ..b } } else { ObbBox { w: b.h, h: b.w, angle, ..b } }
}

/// Ships in neighboring diagonal lanes, seen from above. The lanes are a few pixels apart and go in opposite
/// directions, so the upright boxes of neighbors overlap and the ships do not. One in ten detections is missing, and
/// once in 40 frames a ship is hidden for 4 to 8. The detector describes a box as it likes.
///
/// The ships of a lane speed up and slow down together, which no filter foresees. With `collide`, each has a steady
/// speed of its own instead, and drives through the slower ones ahead.
pub fn diagonal_lanes(seed: u64, frames: usize, collide: bool) -> Vec<TurnedFrame> {
    let mut rng = Random(seed);
    let heading = rng.between(0.6, 0.97);
    let (s, c) = heading.sin_cos();
    let lanes: Vec<_> = (0..6)
        .map(|_| (rng.between(3.0, 8.0), rng.between(0.1, 0.35), rng.between(0.0, std::f32::consts::TAU)))
        .collect();
    let ships: Vec<_> = (0..30)
        .map(|i| {
            let start = 130.0 * (i % 5) as f32 + rng.between(-12.0, 12.0);
            let (size, speed) = ((rng.between(80.0, 100.0), rng.between(16.0, 20.0)), rng.between(2.0, 5.0));
            let hidden_from = (rng.unit() * 40.0) as usize;
            (i / 5, start, speed, size, hidden_from, 4 + (rng.unit() * 5.0) as usize)
        })
        .collect();
    let mut driven = [0.0f32; 6];
    (0..frames)
        .map(|t| {
            for (d, &(top, pace, phase)) in driven.iter_mut().zip(&lanes) {
                *d += top * (0.5 + 0.9 * (phase + pace * t as f32).sin()).clamp(0.0, 1.0);
            }
            let (mut detections, mut ids) = (Vec::new(), Vec::new());
            for (id, &(lane, start, speed, (w, h), hidden_from, gap)) in ships.iter().enumerate() {
                let way = if collide { speed * t as f32 } else { driven[lane] };
                let along = start + if lane % 2 == 0 { way } else { -way };
                let across = 26.0 * lane as f32;
                let (cx, cy) = (400.0 + along * c - across * s, 400.0 + along * s + across * c);
                let hidden = t >= 10 && (t + hidden_from) % 40 < gap;
                if hidden || rng.unit() < 0.1 {
                    continue;
                }
                let mut near = |v: f32, by: f32| v + rng.between(-by, by);
                let b = ObbBox::new(
                    near(cx, 1.5),
                    near(cy, 1.5),
                    near(w, 3.0),
                    near(h, 1.0),
                    near(heading, 0.03),
                );
                let (score, quarters) = (rng.between(0.65, 0.95), (rng.unit() * 8.0) as i32 - 4);
                detections.push(ObbDetection { bbox: redescribe(b, quarters), score, class: 0 });
                ids.push(id as u32);
            }
            TurnedFrame { detections, ids }
        })
        .collect()
}

/// Counts the errors of a tracker that returns, for each frame, the track IDs and the detections they were matched to.
fn count(scene: &[TurnedFrame], mut step: impl FnMut(&TurnedFrame) -> Vec<(u64, usize)>) -> Errors {
    let (mut errors, mut owner, mut ids) = (Errors::default(), BTreeMap::new(), Vec::new());
    for frame in scene {
        let matches = step(frame);
        errors.missed += frame.ids.len() - matches.len();
        errors.objects += frame.ids.len();
        for (track, source) in matches {
            let before = owner.insert(frame.ids[source], track);
            errors.switches += before.is_some_and(|b| b != track) as usize;
            ids.push(track);
        }
    }
    ids.sort_unstable();
    ids.dedup();
    errors.ids = ids.len();
    errors
}

/// Runs `tracker` over rotated detections and counts its errors.
pub fn follow_turned(tracker: &mut ObbTracker, scene: &[TurnedFrame]) -> Errors {
    count(scene, |frame| {
        let tracks = tracker.update(&frame.detections);
        tracks.iter().map(|t| t.track_id).zip(tracker.active_sources()).collect()
    })
}

/// [`follow_turned`] for a tracker that sees only the upright box around each rotated one.
pub fn follow_upright(tracker: &mut MultiObjectTracker, scene: &[TurnedFrame]) -> Errors {
    count(scene, |frame| {
        let upright = |d: &ObbDetection| Detection {
            bbox: Xyxy::from_array(d.bbox.aabb()),
            score: d.score,
            class: d.class,
        };
        let detections: Vec<Detection> = frame.detections.iter().map(upright).collect();
        let tracks = tracker.update(&detections);
        tracks.iter().map(|t| t.track_id).zip(tracker.active_sources()).collect()
    })
}
