//! Camera motion between consecutive frames ([`CameraMotion`]), so tracks move with the picture when the camera does.
//!
//! Everything runs on a grayscale copy of at most [`WORK_SIDE`] pixels per side and its two halvings, each with its
//! local mean removed so a change of exposure does not look like motion:
//!
//! 1. One shift for the whole picture, by exhaustive search on the coarsest level. If few patches agree with the best
//!    one in step 2, the runner-up gets a try: something large may move against the background. If other shifts look
//!    good too, as on tiles or a page of text, so do no shift and a short one.
//! 2. Block matching of textured patches on the middle level, around each of those shifts.
//! 3. Block matching on the finest level around the motions fitted to step 2, then Lucas-Kanade steps for the
//!    fraction of a pixel. Of motions that fit about equally well here, the shortest is used.
//!
//! Detected objects are left out of every step, unless they leave too little background. A seeded RANSAC over pairs of
//! patches rejects the ones that still move on their own, and least squares over the rest gives the affine warp.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::boxes::Xyxy;

use super::frame::{FrameContext, Pixels};
use super::kalman::{BoxFilter, Warp};
use super::shape::{Candidate, Shape};
use super::store::{Memory, TrackStore};

/// Longest side of the finest working level.
const WORK_SIDE: usize = 320;
/// Source rows averaged per working row at most. More would cost time on large frames and add nothing.
const MAX_ROWS: usize = 4;
/// Radius of the window whose mean is removed.
const BLUR: usize = 4;
/// Patch side on the finest and on the middle level.
const PATCH: usize = 16;
const HALF_PATCH: usize = PATCH / 2;
/// Distance between patches on the finest level.
const STEP: usize = 20;
/// Search radius on the middle and on the finest level.
const MIDDLE_RADIUS: i32 = 5;
const FINE_RADIUS: i32 = 2;
/// Least eigenvalue of a patch's gradient matrix, per pixel, that pins the patch down in both directions.
const MIN_TEXTURE: f32 = 6.0;
/// Most of a patch's contrast that a match may leave unexplained.
const MAX_RESIDUAL: f32 = 0.7;
/// A picture repeats if another shift is this close to the best one, where 0 is as good and 1 is like most shifts.
/// Tiles and fences stay below 0.12 nearly always, and photos of other things above 0.18.
const REPEATS: f32 = 0.15;
/// Fewest patches that must agree on a motion.
const MIN_INLIERS: usize = 8;
const HYPOTHESES: usize = 96;
/// Pixels that one step of the search for the whole picture's shift compares.
const BLOCK: usize = 16;

pub_enums! {
    /// How camera motion is found.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum GmcMethod {
        None => "Not at all. A warp given with [`super::FrameContext::with_warp`] still applies.",
        #[default] SparseBlockFlow => "Block matching of sparse patches between consecutive frames, with a robust affine fit.",
    }
}

pub_structs! {
    /// A camera motion in pixels, from a point on the previous frame to the same point on this one:
    /// `x' = a x + b y + tx`, `y' = c x + d y + ty`.
    #[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
    pub struct AffineWarp {
        pub a: f64 => "Change of `x'` with `x`.",
        pub b: f64 => "Change of `x'` with `y`.",
        pub tx: f64 => "Horizontal shift.",
        pub c: f64 => "Change of `y'` with `x`.",
        pub d: f64 => "Change of `y'` with `y`.",
        pub ty: f64 => "Vertical shift.",
    }
}

impl Default for AffineWarp {
    short_fns!(fn default() -> Self => Self::IDENTITY;);
}

impl AffineWarp {
    /// A camera that did not move.
    pub const IDENTITY: AffineWarp = AffineWarp { a: 1.0, b: 0.0, tx: 0.0, c: 0.0, d: 1.0, ty: 0.0 };

    short_fns!(
        pub fn translation(tx: f64, ty: f64) -> Self => AffineWarp { tx, ty, ..Self::IDENTITY } => "A shift of the picture by `(tx, ty)` pixels.";
        #[inline] pub fn apply(&self, x: f64, y: f64) -> (f64, f64) => (self.a * x + self.b * y + self.tx, self.c * x + self.d * y + self.ty) => "Where the point `(x, y)` moves.";
        pub fn scale(&self) -> (f64, f64) => self.scale_along(0.0) => "How much the warp stretches a horizontal and a vertical length.";
    );

    /// How much the warp stretches the two sides of a box turned by `angle`.
    pub(super) fn scale_along(&self, angle: f64) -> (f64, f64) {
        let (s, c) = angle.sin_cos();
        let length = |x: f64, y: f64| (self.a * x + self.b * y).hypot(self.c * x + self.d * y);
        (length(c, s), length(-s, c))
    }

    /// The direction `angle` after the warp, less than half a turn away.
    pub(super) fn turn(&self, angle: f64) -> f64 {
        let (s, c) = angle.sin_cos();
        let (x, y) = (self.a * c + self.b * s, self.c * c + self.d * s);
        // Seen from the old direction.
        angle + (y * c - x * s).atan2(x * c + y * s)
    }

    /// The box around the moved center with the stretched width and height. A camera roll turns the picture, but a
    /// detector still draws upright boxes, so the sides do not mix.
    pub fn apply_box(&self, b: &Xyxy) -> Xyxy {
        let (x1, y1, x2, y2) = (b.x1 as f64, b.y1 as f64, b.x2 as f64, b.y2 as f64);
        let (cx, cy) = self.apply(0.5 * (x1 + x2), 0.5 * (y1 + y2));
        let (sx, sy) = self.scale();
        let (hw, hh) = (0.5 * (x2 - x1) * sx, 0.5 * (y2 - y1) * sy);
        Xyxy::new((cx - hw) as f32, (cy - hh) as f32, (cx + hw) as f32, (cy + hh) as f32)
    }

    /// Whether a camera could have moved like this: not mirrored, not flat, and within limits that keep boxes
    /// representable.
    pub(super) fn is_usable(&self) -> bool {
        let (sx, sy) = self.scale();
        let zoom = 0.01..=100.0;
        // False for values that are not finite, too.
        self.tx.abs() <= 1e6
            && self.ty.abs() <= 1e6
            && zoom.contains(&sx)
            && zoom.contains(&sy)
            && self.a * self.d - self.b * self.c > 0.01 * sx * sy
    }
}

/// Moves every track's state with the camera, and retires the tracks that a run of large motions takes so far away
/// that `f32` cannot hold their next boxes.
pub(super) fn warp_tracks<F: BoxFilter + Warp, M: Memory<F>>(
    store: &mut TrackStore<F, M>,
    warp: &AffineWarp,
) {
    if *warp == AffineWarp::IDENTITY {
        return;
    }
    for tracks in [&mut store.tracked, &mut store.tentative, &mut store.lost] {
        tracks.retain_mut(|t| {
            t.kalman.warp(warp, t.kalman.bbox().angle());
            t.memory.warp(warp);
            t.kalman.bbox().is_in_range()
        });
    }
}

short_fns!(
    #[inline] fn mean(cell: &[u16], reciprocal: u32) -> u8 => ((cell.iter().map(|&v| v as u32).sum::<u32>() * reciprocal + (1 << 15)) >> 16) as u8 => "The sum of `cell` times `reciprocal`, in 1/65536. Several times faster than a division.";
    fn center(p: &Patch) -> [f64; 2] => [(p.x + HALF_PATCH) as f64, (p.y + HALF_PATCH) as f64];
);

fn mean_cells<const N: usize>(sums: &[u16], reciprocal: u32, out: &mut [u8]) {
    for (o, cell) in out.iter_mut().zip(sums.as_chunks::<N>().0) {
        *o = mean(cell, reciprocal);
    }
}

#[derive(Clone, Debug, Default)]
struct Plane {
    w: usize,
    h: usize,
    px: Vec<u8>,
}

impl Plane {
    short_fns!(#[inline] fn row(&self, y: usize) -> &[u8] => &self.px[y * self.w..][..self.w];);

    /// The mean of each `k x k` block of RGB pixels.
    fn reduce(src: Pixels<'_>, k: usize) -> Plane {
        let (w, h) = (src.width / k, src.height / k);
        let (stride, used, step) = (src.width * 3, w * k * 3, k.div_ceil(MAX_ROWS));
        let mut px = vec![0u8; w * h];
        px.par_chunks_mut(w).enumerate().with_min_len(16).for_each_init(
            || vec![0u16; used],
            |sums, (y, out)| {
                sums.fill(0);
                let mut rows = 0u32;
                for sy in (y * k..(y + 1) * k).step_by(step) {
                    for (s, &v) in sums.iter_mut().zip(&src.data[sy * stride..][..used]) {
                        *s += v as u16;
                    }
                    rows += 1;
                }
                // Common sizes get their own loop, which the compiler unrolls.
                let part = (1 << 16) / (rows * (k * 3) as u32);
                match k {
                    1 => mean_cells::<3>(sums, part, out),
                    2 => mean_cells::<6>(sums, part, out),
                    3 => mean_cells::<9>(sums, part, out),
                    4 => mean_cells::<12>(sums, part, out),
                    6 => mean_cells::<18>(sums, part, out),
                    12 => mean_cells::<36>(sums, part, out),
                    _ => {
                        for (o, cell) in out.iter_mut().zip(sums.chunks_exact(k * 3)) {
                            *o = mean(cell, part);
                        }
                    }
                }
            },
        );
        Plane { w, h, px }
    }

    fn halve(&self) -> Plane {
        let (w, h) = (self.w / 2, self.h / 2);
        let mut px = Vec::with_capacity(w * h);
        for y in 0..h {
            let (top, bottom) = (self.row(2 * y).as_chunks().0, self.row(2 * y + 1).as_chunks().0);
            px.extend(
                top.iter()
                    .zip(bottom)
                    .map(|(&[a, b], &[c, d])| ((a as u16 + b as u16 + c as u16 + d as u16 + 2) / 4) as u8),
            );
        }
        Plane { w, h, px }
    }

    /// With [`BLOCK`] columns of zeros on the right, so a row can be read in whole blocks from any column.
    fn padded(&self) -> Plane {
        let mut px = Vec::with_capacity((self.w + BLOCK) * self.h);
        for row in self.px.chunks_exact(self.w) {
            px.extend_from_slice(row);
            px.extend_from_slice(&[0; BLOCK]);
        }
        Plane { w: self.w + BLOCK, h: self.h, px }
    }

    /// `128 + pixel - mean of the window around it`, with the border pixels repeated outwards.
    fn flatten(&self) -> Plane {
        const SIDE: usize = 2 * BLUR + 1;
        const AREA: u16 = (SIDE * SIDE) as u16;
        const RECIPROCAL: u32 = (1 << 16) / AREA as u32;
        let (w, h) = (self.w, self.h);
        let mut across = vec![0u16; w * h];
        let mut padded = vec![0u16; w + 2 * BLUR];
        for (row, out) in self.px.chunks_exact(w).zip(across.chunks_exact_mut(w)) {
            padded[..BLUR].fill(row[0] as u16);
            padded[BLUR + w..].fill(row[w - 1] as u16);
            for (p, &v) in padded[BLUR..].iter_mut().zip(row) {
                *p = v as u16;
            }
            for (o, window) in out.iter_mut().zip(padded.windows(SIDE)) {
                let window: &[u16; SIDE] = window.try_into().unwrap();
                *o = window.iter().sum();
            }
        }
        let line = |y: isize| &across[y.clamp(0, h as isize - 1) as usize * w..][..w];
        let mut sums = vec![AREA / 2; w];
        for y in -(BLUR as isize)..=BLUR as isize {
            for (s, &v) in sums.iter_mut().zip(line(y)) {
                *s += v;
            }
        }
        let mut px = vec![0u8; w * h];
        for y in 0..h {
            for ((o, &v), &s) in px[y * w..][..w].iter_mut().zip(self.row(y)).zip(&sums) {
                let mean = ((s as u32 * RECIPROCAL) >> 16) as i16;
                *o = (128 + v as i16 - mean).clamp(0, 255) as u8;
            }
            let y = y as isize;
            let (enter, leave) = (line(y + BLUR as isize + 1), line(y - BLUR as isize));
            for ((s, &e), &l) in sums.iter_mut().zip(enter).zip(leave) {
                *s = *s + e - l;
            }
        }
        Plane { w, h, px }
    }
}

/// Sum of absolute differences. One instruction for 8 or 16 bytes.
#[inline]
fn sad<const N: usize>(a: &[u8; N], b: &[u8; N]) -> u32 {
    a.iter().zip(b).map(|(&x, &y)| x.abs_diff(y) as u32).sum()
}

/// Differences count up to this in the search for the whole picture's shift, so an object that nobody reported cannot
/// outweigh the background.
const MAX_DIFFERENCE: u8 = 24;

/// Two rows of a level and their background masks, all of one length.
struct RowPair<'a> {
    a: &'a [u8],
    b: &'a [u8],
    keep_a: &'a [u8],
    keep_b: &'a [u8],
}

impl RowPair<'_> {
    /// Sum of the capped differences of the pixels that both masks keep, and `0xff` times their number.
    fn difference(&self) -> (u32, u32) {
        // The loops over whole buffers vectorize. One loop that also adds up does not.
        const LONGEST: usize = (WORK_SIDE / 4).next_multiple_of(BLOCK);
        let (mut both, mut off) = ([0u8; LONGEST], [0u8; LONGEST]);
        let n = self.a.len();
        let (both, off) = (&mut both[..n], &mut off[..n]);
        for ((m, &a), &b) in both.iter_mut().zip(self.keep_a).zip(self.keep_b) {
            *m = a & b;
        }
        for (((o, &a), &b), &m) in off.iter_mut().zip(self.a).zip(self.b).zip(&*both) {
            *o = a.abs_diff(b).min(MAX_DIFFERENCE) & m;
        }
        let sum = |v: &[u8]| v.as_chunks().0.iter().map(|c| sad(c, &[0; BLOCK])).sum::<u32>();
        (sum(off), sum(both))
    }
}

/// A textured square on the finest level, with what Lucas-Kanade needs of it.
#[derive(Clone, Debug)]
struct Patch {
    x: usize,
    y: usize,
    /// Inverse of the gradient matrix `[xx, xy, yy]`.
    inverse: [f32; 3],
    on_object: bool,
}

/// `0xff` for each pixel of a level that is background, `0` where an object is. `k` is the number of source pixels per
/// pixel of the level.
fn background(level: &Plane, objects: &[Xyxy], k: f32) -> Plane {
    let mut mask = vec![0xffu8; level.px.len()];
    for b in objects {
        let at = |v: f32, side: usize| (v / k).clamp(0.0, side as f32);
        let columns = at(b.x1, level.w) as usize..at(b.x2, level.w).ceil() as usize;
        for y in at(b.y1, level.h) as usize..at(b.y2, level.h).ceil() as usize {
            if let Some(row) = mask[y * level.w..][..level.w].get_mut(columns.clone()) {
                row.fill(0);
            }
        }
    }
    Plane { w: level.w, h: level.h, px: mask }
}

/// A patch center on the previous frame and where it is now, in working pixels.
type Match = ([f64; 2], [f64; 2]);

/// A frame ready to be compared.
#[derive(Clone, Debug)]
struct Prepared {
    source: (usize, usize),
    /// The finest and the middle level.
    levels: [Plane; 2],
    patches: Vec<Patch>,
    /// The coarsest level and its [`background`], both [`Plane::padded`].
    coarse: Plane,
    background: Plane,
}

impl Prepared {
    /// `k` is the number of source pixels per pixel of the finest level.
    fn new(frame: Pixels<'_>, k: usize, objects: &[Xyxy]) -> Self {
        let fine = Plane::reduce(frame, k);
        let middle = fine.halve();
        let coarse = middle.halve();
        let (levels, coarse) = ([fine.flatten(), middle.flatten()], coarse.flatten());
        let mut patches = find_patches(&levels[0], objects, k as f32);
        // In a crowd the objects cover the background. Most of them still follow the camera.
        let crowded = patches.iter().filter(|p| !p.on_object).count() < 2 * MIN_INLIERS;
        let objects = if crowded { &[] } else { objects };
        patches.retain(|p| crowded || !p.on_object);
        let background = background(&coarse, objects, 4.0 * k as f32).padded();
        Prepared { source: (frame.width, frame.height), levels, patches, coarse: coarse.padded(), background }
    }
}

/// Estimates the camera motion between consecutive frames. The result depends only on the frames and boxes.
#[derive(Clone, Debug, Default)]
pub struct CameraMotion {
    previous: Option<Prepared>,
}

impl CameraMotion {
    short_fns!(
        pub fn new() -> Self => Self::default() => "An estimator that has seen no frame.";
        pub fn reset(&mut self) => { self.previous = None; } => "Forgets the last frame.";
    );

    /// The motion from the last frame to this one: `width * height * 3` bytes, `R G B` per pixel. `objects` are the
    /// boxes of this frame that may move on their own. They are left out unless that leaves too little background, so
    /// one that fills the picture can be mistaken for the camera.
    ///
    /// The result is [`AffineWarp::IDENTITY`] for the first frame, after a change of size, and when too few patches
    /// agree, as on a scene cut, a blank wall or a picture of less than about 100 pixels per side.
    pub fn estimate(
        &mut self,
        width: u32,
        height: u32,
        rgb: &[u8],
        objects: &[Xyxy],
    ) -> crate::Result<AffineWarp> {
        let frame = FrameContext::new().with_rgb(width, height, rgb)?;
        Ok(frame.pixels.map_or(AffineWarp::IDENTITY, |p| self.step(p, objects, true)))
    }

    /// The motion a tracker should apply: the caller's if given, else the one found by `method`. The next frame is
    /// compared with this one or, if its pixels are not known, with none.
    pub(super) fn follow<B: Shape>(
        &mut self,
        method: GmcMethod,
        frame: &FrameContext<'_>,
        dets: &[Candidate<B>],
    ) -> AffineWarp {
        let found = match (method, frame.pixels) {
            (GmcMethod::SparseBlockFlow, Some(pixels)) => {
                let objects: Vec<Xyxy> = dets.iter().map(|d| d.bbox.bounds()).collect();
                self.step(pixels, &objects, frame.warp.is_none())
            }
            _ => {
                self.reset();
                AffineWarp::IDENTITY
            }
        };
        frame.warp.unwrap_or(found)
    }

    /// Remembers this frame and, if `compare`, returns the motion since the last one.
    fn step(&mut self, frame: Pixels<'_>, objects: &[Xyxy], compare: bool) -> AffineWarp {
        let k = frame.width.max(frame.height).div_ceil(WORK_SIDE);
        if frame.width / k < 4 * PATCH || frame.height / k < 4 * PATCH {
            self.previous = None;
            return AffineWarp::IDENTITY;
        }
        let current = Prepared::new(frame, k, objects);
        let warp = self
            .previous
            .as_ref()
            .filter(|p| compare && p.source == current.source)
            .and_then(|p| register(p, &current))
            .map(|w| AffineWarp { tx: w.tx * k as f64, ty: w.ty * k as f64, ..w })
            .unwrap_or_default();
        self.previous = Some(current);
        warp
    }
}

/// Twice the gradient along one row of a patch. The patch must not touch the picture's border.
#[inline]
fn gradients(p: &Plane, x: usize, y: usize) -> ([i16; PATCH], [i16; PATCH]) {
    let sides: &[u8; PATCH + 2] = p.row(y)[x - 1..][..PATCH + 2].try_into().unwrap();
    let above: &[u8; PATCH] = p.row(y - 1)[x..][..PATCH].try_into().unwrap();
    let below: &[u8; PATCH] = p.row(y + 1)[x..][..PATCH].try_into().unwrap();
    (
        std::array::from_fn(|i| sides[i + 2] as i16 - sides[i] as i16),
        std::array::from_fn(|i| below[i] as i16 - above[i] as i16),
    )
}

fn find_patches(plane: &Plane, objects: &[Xyxy], k: f32) -> Vec<Patch> {
    let mut patches = Vec::new();
    let last = |side: usize| side - PATCH - BLUR;
    for y in (BLUR..=last(plane.h)).step_by(STEP) {
        for x in (BLUR..=last(plane.w)).step_by(STEP) {
            let mut sums = [0i32; 3];
            for py in y..y + PATCH {
                let (gx, gy) = gradients(plane, x, py);
                let dot = |a: &[i16; PATCH], b: &[i16; PATCH]| -> i32 {
                    a.iter().zip(b).map(|(&a, &b)| a as i32 * b as i32).sum()
                };
                sums = [sums[0] + dot(&gx, &gx), sums[1] + dot(&gx, &gy), sums[2] + dot(&gy, &gy)];
            }
            let [xx, xy, yy] = sums.map(|v| 0.25 * v as f32);
            let least = 0.5 * (xx + yy - ((xx - yy).powi(2) + 4.0 * xy * xy).sqrt());
            if least < MIN_TEXTURE * (PATCH * PATCH) as f32 {
                continue;
            }
            let det = xx * yy - xy * xy;
            let area = Xyxy::new(x as f32, y as f32, (x + PATCH) as f32, (y + PATCH) as f32).scale(k, k);
            let on_object = objects.iter().any(|b| !super::assign::disjoint(&area, b));
            patches.push(Patch { x, y, inverse: [yy / det, -xy / det, xx / det], on_object });
        }
    }
    patches
}

/// The motion in pixels of the finest level.
fn register(prev: &Prepared, cur: &Prepared) -> Option<AffineWarp> {
    if prev.patches.len() < MIN_INLIERS {
        return None;
    }
    // The motion around a shift on the middle level, and the one around a guess on the finest.
    let rough = |(dx, dy): (i32, i32)| {
        let start = AffineWarp::translation(4.0 * dx as f64, 4.0 * dy as f64);
        fit(&matches(&prev.patches, |p| middle_match(p, &prev.levels[1], &cur.levels[1], &start)), 2.5, false)
    };
    let exact = |guess: &AffineWarp| {
        fit(&matches(&prev.patches, |p| fine_match(p, &prev.levels[0], &cur.levels[0], guess)), 0.75, true)
    };
    let shifts = global_shifts(prev, cur);
    let mut guesses = Vec::with_capacity(5);
    let best = rough(shifts.best);
    guesses.extend(best);
    if !shifts.repeats && best.is_none_or(|b| b.1 * 2 <= prev.patches.len()) {
        guesses.extend(shifts.second.and_then(rough));
    }
    if shifts.repeats || shifts.short.is_some() {
        guesses.extend(rough((0, 0)));
        guesses.extend(shifts.short.and_then(rough));
        guesses.push((AffineWarp::IDENTITY, 0));
    }
    // Only the finest level can choose: on the middle one, a wrong motion by whole pixels fits better than the right
    // one by half a pixel.
    let (w, h) = (prev.levels[0].w as f64, prev.levels[0].h as f64);
    let apart = |a: &AffineWarp, b: &AffineWarp| {
        let corners = [(0.0, 0.0), (w, 0.0), (0.0, h), (w, h)].map(|(x, y)| (a.apply(x, y), b.apply(x, y)));
        corners.iter().map(|(p, q)| (p.0 - q.0).hypot(p.1 - q.1)).fold(0.0, f64::max)
    };
    let mut found: Vec<(AffineWarp, usize)> = Vec::with_capacity(guesses.len());
    for (i, (guess, _)) in guesses.iter().enumerate() {
        // Guesses within a pixel of each other end in the same motion.
        if guesses[..i].iter().all(|(other, _)| apart(guess, other) > 1.0) {
            found.extend(exact(guess));
        }
    }
    let most = found.iter().map(|f| f.1).max()?;
    // Of motions that fit about equally well, the camera most likely made the shortest. On tiles one that is wrong by
    // some of them can fit a little better, while on a page of text a wrong one fits much worse.
    let least = if shifts.repeats { 0.6 } else { 0.95 } * most as f64;
    let good = found.iter().filter(|f| f.1 as f64 >= least);
    let length = |warp: &AffineWarp| apart(warp, &AffineWarp::IDENTITY);
    good.min_by(|a, b| length(&a.0).total_cmp(&length(&b.0))).map(|f| f.0)
}

fn matches(patches: &[Patch], one: impl Fn(&Patch) -> Option<Match> + Sync + Send) -> Vec<Match> {
    patches.par_iter().with_min_len(64).filter_map(one).collect()
}

/// Shifts of the whole picture to start from, in pixels of the coarsest level.
#[derive(Default)]
struct Shifts {
    /// The one with the lowest mean difference where the backgrounds overlap.
    best: (i32, i32),
    /// The best one that is not next to it.
    second: Option<(i32, i32)>,
    /// The shortest other one that is not much worse. If the picture repeats, the best one counts too, and one longer
    /// than a tile does not.
    short: Option<(i32, i32)>,
    /// Several shifts fit about as well as the best, as on tiles or a fence. Then the best one means little: a shift
    /// that is wrong by some tiles fits better than the right one if that falls between two pixels.
    repeats: bool,
}

fn global_shifts(prev: &Prepared, cur: &Prepared) -> Shifts {
    // The background mask leaves the padding out.
    let stride = prev.coarse.w;
    let (w, h) = ((stride - BLOCK) as i32, prev.coarse.h as i32);
    let (rx, ry) = (w / 5, h / 5);
    let across = (2 * rx + 1) as usize;
    // The mean difference of each shift, row by row. Infinite where too little background is in common to tell.
    let mut means = Vec::with_capacity(across * (2 * ry + 1) as usize);
    for dy in -ry..=ry {
        for dx in -rx..=rx {
            let (x0, y0) = ((-dx).max(0) as usize, (-dy).max(0));
            let n = ((w - dx.abs()) as usize).next_multiple_of(BLOCK);
            let (mut sum, mut pixels) = (0u32, 0u32);
            for y in (y0..h - dy.max(0)).step_by(2) {
                let from = y as usize * stride + x0;
                let to = (y + dy) as usize * stride + dx.max(0) as usize;
                let rows = RowPair {
                    a: &prev.coarse.px[from..][..n],
                    b: &cur.coarse.px[to..][..n],
                    keep_a: &prev.background.px[from..][..n],
                    keep_b: &cur.background.px[to..][..n],
                };
                let (difference, kept) = rows.difference();
                (sum, pixels) = (sum + difference, pixels + kept);
            }
            pixels /= 0xff;
            let enough = pixels as i32 > w * h / 20;
            means.push(if enough { sum as f32 / pixels as f32 } else { f32::INFINITY });
        }
    }
    let shift = |i: usize| ((i % across) as i32 - rx, (i / across) as i32 - ry);
    let length = |i: usize| shift(i).0.pow(2) + shift(i).1.pow(2);
    let known = || (0..means.len()).filter(|&i| means[i].is_finite());
    // Prefer the shorter shift when nothing tells two apart.
    let lowest = |a: &usize, b: &usize| means[*a].total_cmp(&means[*b]).then(length(*a).cmp(&length(*b)));
    let Some(best) = known().min_by(lowest) else { return Shifts::default() };
    let gap = |i: usize| {
        let (a, b) = (shift(i), shift(best));
        (a.0 - b.0).abs().max((a.1 - b.1).abs())
    };
    // How far a shift is from the best one to a typical one.
    let mut sorted: Vec<f32> = known().map(|i| means[i]).collect();
    let middle = sorted.len() / 2;
    let typical = *sorted.select_nth_unstable_by(middle, f32::total_cmp).1;
    let within = |i: usize, part: f32| means[i] - means[best] <= part * (typical - means[best]);
    // The other good ones: not much worse, and no neighbor beats them.
    let good: Vec<usize> = known()
        .filter(|&i| i != best && within(i, 0.5))
        .filter(|&i| {
            let (x, y) = (i % across, i / across);
            let rows = y.saturating_sub(1)..=(y + 1).min(means.len() / across - 1);
            let columns = x.saturating_sub(1)..=(x + 1).min(across - 1);
            rows.flat_map(|y| columns.clone().map(move |x| y * across + x)).all(|n| means[n] >= means[i])
        })
        .collect();
    let repeats = good.iter().filter(|&&i| within(i, REPEATS) && gap(i) > 3).nth(1).is_some();
    let mut short = good.iter().copied().min_by_key(|&i| length(i));
    if repeats {
        // The right one is not longer than a tile, which is what separates two good shifts.
        let tile = good.iter().map(|&i| gap(i)).min().unwrap_or(0);
        let reach = |i: usize| shift(i).0.abs().max(shift(i).1.abs());
        short = short.into_iter().chain([best]).min_by_key(|&i| length(i)).filter(|&i| reach(i) <= tile);
    }
    Shifts {
        best: shift(best),
        second: known().filter(|&i| gap(i) > 3).min_by(lowest).map(shift),
        short: short.map(shift),
        repeats,
    }
}

/// The integer position near `around` where the `N x N` patch at `(x, y)` fits best. None if it fits nowhere, or best on
/// the rim of the search, where a better place may be just outside.
fn block_match<const N: usize>(
    (prev, x, y): (&Plane, usize, usize),
    cur: &Plane,
    around: (i32, i32),
    radius: i32,
) -> Option<(usize, usize)> {
    let patch: [&[u8; N]; N] = std::array::from_fn(|i| prev.row(y + i)[x..x + N].try_into().unwrap());
    let (max_x, max_y) = (cur.w as i32 - N as i32, cur.h as i32 - N as i32);
    // What is left at the right place is small next to the patch's own contrast. In another scene it is not.
    let contrast: u32 = patch.iter().map(|row| sad(row, &[128; N])).sum();
    let (mut best, mut at) = ((contrast as f32 * MAX_RESIDUAL) as u32, None);
    let mut consider = |dx: i32, dy: i32| {
        let (qx, qy) = (around.0 + dx, around.1 + dy);
        if qx < 0 || qy < 0 || qx > max_x || qy > max_y {
            return;
        }
        let mut sum = 0;
        for (i, a) in patch.iter().enumerate() {
            let b: &[u8; N] = cur.row(qy as usize + i)[qx as usize..][..N].try_into().unwrap();
            sum += sad(a, b);
            if sum >= best {
                return;
            }
        }
        (best, at) = (sum, Some((dx, dy)));
    };
    // From the middle outwards, so a good match is known early and most of the others stop after a few rows.
    for ring in 0..=radius {
        for i in -ring..=ring {
            for (dx, dy) in [(i, -ring), (i, ring), (-ring, i), (ring, i)] {
                consider(dx, dy);
            }
        }
    }
    let (dx, dy) = at?;
    let inside = dx.abs() < radius && dy.abs() < radius;
    inside.then(|| ((around.0 + dx) as usize, (around.1 + dy) as usize))
}

fn middle_match(p: &Patch, prev: &Plane, cur: &Plane, start: &AffineWarp) -> Option<Match> {
    let from = center(p);
    let (x, y) = start.apply(from[0], from[1]);
    // The same area, at half the resolution.
    let corner = |v: f64| ((v - HALF_PATCH as f64) / 2.0).round() as i32;
    let source = (prev, p.x / 2, p.y / 2);
    let (qx, qy) = block_match::<HALF_PATCH>(source, cur, (corner(x), corner(y)), MIDDLE_RADIUS)?;
    let moved = |q: usize, p: usize, from: f64| from + 2.0 * (q as f64 - (p / 2) as f64);
    Some((from, [moved(qx, p.x, from[0]), moved(qy, p.y, from[1])]))
}

fn fine_match(p: &Patch, prev: &Plane, cur: &Plane, guess: &AffineWarp) -> Option<Match> {
    let from = center(p);
    let (x, y) = guess.apply(from[0], from[1]);
    let corner = |v: f64| (v - HALF_PATCH as f64).round() as i32;
    let (qx, qy) = block_match::<PATCH>((prev, p.x, p.y), cur, (corner(x), corner(y)), FINE_RADIUS)?;
    let (mut fx, mut fy) = (qx as f32, qy as f32);
    for _ in 0..3 {
        let (dx, dy) = lucas_kanade(p, prev, cur, fx, fy)?;
        (fx, fy) = (fx + dx, fy + dy);
        if dx.abs().max(dy.abs()) < 0.02 {
            break;
        }
    }
    // The best integer position is at most a pixel off. Farther means the patch does not follow its gradient.
    let near = (fx - qx as f32).abs() <= 1.0 && (fy - qy as f32).abs() <= 1.0;
    let half = HALF_PATCH as f64;
    near.then_some((from, [fx as f64 + half, fy as f64 + half]))
}

/// One step of the patch at `(fx, fy)` toward where its brightness is the same. None at the picture's border.
fn lucas_kanade(p: &Patch, prev: &Plane, cur: &Plane, fx: f32, fy: f32) -> Option<(f32, f32)> {
    let (x0, y0) = (fx.floor(), fy.floor());
    if x0 < 0.0 || y0 < 0.0 || x0 as usize + PATCH >= cur.w || y0 as usize + PATCH >= cur.h {
        return None;
    }
    let (ax, ay, x0, y0) = (fx - x0, fy - y0, x0 as usize, y0 as usize);
    // One sum per column, since a single sum of floats would have to be added up in order.
    let (mut bx, mut by) = ([0.0f32; PATCH], [0.0f32; PATCH]);
    for i in 0..PATCH {
        let old: &[u8; PATCH] = prev.row(p.y + i)[p.x..][..PATCH].try_into().unwrap();
        let (gx, gy) = gradients(prev, p.x, p.y + i);
        let floats = |y: usize| -> [f32; PATCH + 1] {
            let row: &[u8; PATCH + 1] = cur.row(y)[x0..][..PATCH + 1].try_into().unwrap();
            row.map(|v| v as f32)
        };
        let (top, bottom) = (floats(y0 + i), floats(y0 + i + 1));
        for j in 0..PATCH {
            let t = top[j] + ax * (top[j + 1] - top[j]);
            let b = bottom[j] + ax * (bottom[j + 1] - bottom[j]);
            let difference = old[j] as f32 - (t + ay * (b - t));
            bx[j] += gx[j] as f32 * difference;
            by[j] += gy[j] as f32 * difference;
        }
    }
    let [bx, by] = [bx, by].map(|b| 0.5 * b.iter().sum::<f32>());
    let [ixx, ixy, iyy] = p.inverse;
    Some((ixx * bx + ixy * by, ixy * bx + iyy * by))
}

/// The motion that most matches agree on to within `tolerance` pixels and how many do, or none if too few do.
fn fit(matches: &[Match], tolerance: f64, affine: bool) -> Option<(AffineWarp, usize)> {
    let n = matches.len();
    let needed = MIN_INLIERS.max(n * 3 / 10);
    if n < needed {
        return None;
    }
    let inliers = |w: &AffineWarp| {
        let limit = tolerance * tolerance;
        let w = *w;
        matches.iter().filter(move |(p, q)| {
            let (x, y) = w.apply(p[0], p[1]);
            (x - q[0]).powi(2) + (y - q[1]).powi(2) <= limit
        })
    };

    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut pick = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 33) % n as u64) as usize
    };
    let mut best = (0, AffineWarp::IDENTITY);
    for _ in 0..HYPOTHESES {
        let pair = [matches[pick()], matches[pick()]];
        let Some(w) = similarity(pair.iter()) else { continue };
        let votes = inliers(&w).count();
        if votes > best.0 {
            best = (votes, w);
        }
    }

    let mut warp = best.1;
    for round in 0..4 {
        let kept = inliers(&warp);
        if kept.clone().count() < needed {
            return None;
        }
        let full = if affine && round >= 2 { full_affine(kept.clone()) } else { None };
        warp = full.or_else(|| similarity(kept))?;
    }
    // Faster zooms and rolls do not happen between two frames. A fit that shows one is wrong.
    let (sx, sy) = warp.scale();
    let calm = |s: f64| (0.7..=1.4).contains(&s);
    let agree = inliers(&warp).count();
    (agree >= needed && calm(sx) && calm(sy) && warp.a > 0.8 * sx && warp.d > 0.8 * sy)
        .then_some((warp, agree))
}

/// Means of both sides and the number of matches.
fn centroids<'a>(m: impl Iterator<Item = &'a Match>) -> ([f64; 2], [f64; 2], f64) {
    let (mut p, mut q, mut n) = ([0.0; 2], [0.0; 2], 0.0);
    for (a, b) in m {
        for i in 0..2 {
            p[i] += a[i];
            q[i] += b[i];
        }
        n += 1.0;
    }
    (p.map(|v| v / n), q.map(|v| v / n), n)
}

/// Least squares for a shift, a rotation and one scale. None if the points nearly coincide.
fn similarity<'a>(m: impl Iterator<Item = &'a Match> + Clone) -> Option<AffineWarp> {
    let (p0, q0, n) = centroids(m.clone());
    let (mut spread, mut dot, mut cross) = (0.0, 0.0, 0.0);
    for (p, q) in m {
        let (x, y, u, v) = (p[0] - p0[0], p[1] - p0[1], q[0] - q0[0], q[1] - q0[1]);
        spread += x * x + y * y;
        dot += x * u + y * v;
        cross += x * v - y * u;
    }
    if spread < 100.0 * n {
        return None;
    }
    let (a, c) = (dot / spread, cross / spread);
    Some(through(p0, q0, [a, -c, c, a]))
}

/// Least squares for all six values. None unless the points spread in both directions.
fn full_affine<'a>(m: impl Iterator<Item = &'a Match> + Clone) -> Option<AffineWarp> {
    let (p0, q0, n) = centroids(m.clone());
    let (mut xx, mut xy, mut yy, mut to) = (0.0, 0.0, 0.0, [0.0; 4]);
    for (p, q) in m {
        let (x, y, u, v) = (p[0] - p0[0], p[1] - p0[1], q[0] - q0[0], q[1] - q0[1]);
        (xx, xy, yy) = (xx + x * x, xy + x * y, yy + y * y);
        to = [to[0] + x * u, to[1] + y * u, to[2] + x * v, to[3] + y * v];
    }
    let least = 0.5 * (xx + yy - ((xx - yy).powi(2) + 4.0 * xy * xy).sqrt());
    if n < 2.0 * MIN_INLIERS as f64 || least < 400.0 * n {
        return None;
    }
    let det = xx * yy - xy * xy;
    let solve = |x: f64, y: f64| ((yy * x - xy * y) / det, (xx * y - xy * x) / det);
    let ((a, b), (c, d)) = (solve(to[0], to[1]), solve(to[2], to[3]));
    Some(through(p0, q0, [a, b, c, d]))
}

/// The warp with this linear part that takes `p` to `q`.
fn through(p: [f64; 2], q: [f64; 2], [a, b, c, d]: [f64; 4]) -> AffineWarp {
    AffineWarp { a, b, c, d, tx: q[0] - a * p[0] - b * p[1], ty: q[1] - c * p[0] - d * p[1] }
}
